// =============================================================================
// omp_modal_freq — undamped/damped modal analysis, frequency response
// (omp_freq_prepare/solve/response/show/maxabs), linear buckling, and
// arc-length static continuation.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/SparseLU>

#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/physics/ChBucklingAnalysis.h"
#include "chrono/physics/ChModalAnalysisDamped.h"
#include "chrono/physics/ChModalAnalysisUndamped.h"
#include "chrono/solver/ChDirectSolverLScomplex.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"
#include "chrono/solver/ChGeneralizedEigenSolverSym.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/timestepper/ChStaticArcLengthAnalysis.h"

#include <Eigen/Eigenvalues>  // after the Chrono headers (Chrono installs an Eigen plugin)

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;
using namespace omp;

namespace {

// Modal and frequency analyses linearize the constraints as equalities: leave out the joint stops
// that are not in contact while this object lives.
struct ReleaseFreeStops {
    OmpSys* s;
    std::vector<ChConstraint*> released;
    explicit ReleaseFreeStops(OmpSys* sys) : s(sys) {
        for (auto c : s->limits) {
            if (c->IsActive() && !s->engaged_limits.count(c)) {
                c->SetActive(false);
                released.push_back(c);
            }
        }
    }
    ~ReleaseFreeStops() {
        for (auto c : released)
            c->SetActive(true);
        if (!released.empty())
            s->sys.Setup();
    }
};

}  // namespace

// ---------------------------------------------------------------------------- modal

// ---- modal analysis: (w^2 M + w R + K) x = 0, Cq x = 0 (undamped: R = 0)

// The assembly's variables, stiffness blocks and constraints in a descriptor of their own; the
// system's descriptor is put back when this object goes out of scope.
struct ModalDescriptor {
    ChAssembly& assembly;
    std::shared_ptr<ChSystemDescriptor> backup;
    ChSystemDescriptor desc;
    int n = 0, m = 0;  // variables, constraints
    explicit ModalDescriptor(ChAssembly& a) : assembly(a) {
        backup = a.GetSystem()->GetSystemDescriptor();
        desc.BeginInsertion();
        a.InjectVariables(desc);
        a.InjectKRMMatrices(desc);
        a.InjectConstraints(desc);
        desc.EndInsertion();
        n = desc.CountActiveVariables();
        m = desc.CountActiveConstraints();
    }
    ~ModalDescriptor() {
        if (backup) {
            assembly.GetSystem()->SetSystemDescriptor(backup);
            assembly.Setup();
        }
    }
    ChSparseMatrix Jacobian() {
        assembly.LoadConstraintJacobians();
        ChSparsityPatternLearner spl(m, n);
        desc.PasteConstraintsJacobianMatrixInto(spl);
        ChSparseMatrix Cq(m, n);
        spl.Apply(Cq);
        Cq.setZeroValues();
        desc.PasteConstraintsJacobianMatrixInto(Cq);
        return Cq;
    }
};

// models up to this many variables may be solved densely
static const int kDenseModalLimit = 2000;

// Chooses between the dense and the iterative solution; `free` is the number of motions the
// constraints leave (a lower bound when that is already enough to decide).
static bool UseDenseModes(ChAssembly& assembly, int nmodes, bool damped, int& free) {
    ModalDescriptor d(assembly);
    // Damped FEA systems with Rayleigh stiffness damping (R = beta * K) have a dense cluster of
    // non-oscillatory overdamped poles around lambda = -1/beta that stalls shift-and-invert
    // Krylov-Schur even at moderate DOF counts (e.g. plate_modal n = 648, block_modal n = 540).
    // Dense null-space reduction solves damped systems up to 800 variables reliably and cleanly.
    if (damped && d.n <= 800) {
        free = d.n - d.m;
        return true;
    }
    const long wanted = 3L * nmodes;
    auto many = [&](int f) { return f > 100 && wanted < f; };
    free = d.n - d.m;
    if (!many(free)) {
        // few motions, or redundant constraints: count the independent constraints
        free = d.n;
        if (d.m > 0 && d.n > 0) {
            Eigen::SparseMatrix<double> CqT = Eigen::SparseMatrix<double>(d.Jacobian().transpose());
            CqT.makeCompressed();
            Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> qr(CqT);
            free = d.n - (int)qr.rank();
        }
    }
    // The iterative Krylov-Schur solvers need far more motions than requested modes: otherwise
    // they return the infinite eigenvalues of the constraint rows as modes, return nothing, or
    // (damped) read past their arrays.
    return d.n <= kDenseModalLimit && (d.n < 40 || !many(free));
}

struct ModeShape {
    std::complex<double> w;  // eigenvalue [rad/s]
    Eigen::VectorXcd x;
};

// The `nmodes` modes of smallest |w|, each shape turned so that its largest entry is real.
static void StoreModes(std::vector<ModeShape>& modes, int n, int nmodes, bool damped,
                       ChMatrixDynamic<std::complex<double>>& eigvects, ChVectorDynamic<double>& freq,
                       ChVectorDynamic<double>& zeta) {
    std::stable_sort(modes.begin(), modes.end(),
                     [](const ModeShape& a, const ModeShape& b) { return std::abs(a.w) < std::abs(b.w); });
    const int found = std::min<int>(nmodes, (int)modes.size());
    eigvects.resize(n, found);
    freq.resize(found);
    zeta.resize(found);
    for (int i = 0; i < found; i++) {
        Eigen::VectorXcd x = modes[i].x;
        Eigen::Index big = 0;
        if (x.size() > 0 && x.cwiseAbs().maxCoeff(&big) > 0)
            x *= std::conj(x(big)) / std::abs(x(big));
        if (!damped)
            x = x.real().cast<std::complex<double>>().eval();
        eigvects.col(i) = x;
        const std::complex<double> w = modes[i].w;
        freq(i) = std::abs(w) / CH_2PI;
        zeta(i) = damped && std::abs(w) > 0 ? -w.real() / std::abs(w) : 0.0;
    }
}

// true for an eigenvalue that repeats another mode: the conjugate of a kept one, or (undamped) the
// mirror image of a real root
static bool RepeatedRoot(std::complex<double> w, bool damped) {
    const double tol = 1e-9 * std::abs(w);
    return w.imag() < -tol || (!damped && std::abs(w.imag()) <= tol && w.real() < -tol);
}

// Dense solution: the constraints are removed first, by restricting x to the null space of Cq, so
// that exactly the modes the model has are returned.
static void DenseModes(ChAssembly& assembly, int nmodes, bool damped, ChMatrixDynamic<std::complex<double>>& eigvects,
                       ChVectorDynamic<double>& freq, ChVectorDynamic<double>& zeta) {
    ModalDescriptor d(assembly);
    const int n = d.n;
    auto krm = [&](double kf, double rf, double mf) {
        assembly.LoadKRMMatrices(kf, rf, mf);
        d.desc.SetMassFactor(mf);
        ChSparsityPatternLearner spl(n, n);
        d.desc.PasteMassKRMMatrixInto(spl);
        ChSparseMatrix S(n, n);
        spl.Apply(S);
        S.setZeroValues();
        d.desc.PasteMassKRMMatrixInto(S);
        return Eigen::MatrixXd(S);
    };
    Eigen::MatrixXd K = krm(1, 0, 0), M = krm(0, 0, 1);
    Eigen::MatrixXd R = damped ? krm(0, 1, 0) : Eigen::MatrixXd::Zero(n, n);
    // basis Z of the motions the constraints allow
    Eigen::MatrixXd Z = Eigen::MatrixXd::Identity(n, n);
    if (d.m > 0 && n > 0) {
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Eigen::MatrixXd(d.Jacobian()).transpose());
        qr.setThreshold(1e-10);
        Eigen::MatrixXd Q = qr.householderQ();
        Z = Q.rightCols(n - qr.rank());
    }

    std::vector<ModeShape> modes;
    const int r = (int)Z.cols();
    if (r > 0) {
        Eigen::MatrixXd Kr = Z.transpose() * K * Z, Rr = Z.transpose() * R * Z, Mr = Z.transpose() * M * Z;
        // Kr = F G (rank k): with e = G q as position states, a motion without stiffness adds no
        // defective double zero eigenvalue
        Eigen::BDCSVD<Eigen::MatrixXd> svd(Kr, Eigen::ComputeFullU | Eigen::ComputeFullV);
        svd.setThreshold(1e-12);
        const int k = svd.singularValues()(0) > 0 ? (int)svd.rank() : 0;
        Eigen::VectorXd root = svd.singularValues().head(k).cwiseSqrt();
        Eigen::MatrixXd F = svd.matrixU().leftCols(k) * root.asDiagonal();
        Eigen::MatrixXd G = root.asDiagonal() * svd.matrixV().leftCols(k).transpose();
        // rigid-body modes (0 Hz): the null space of Kr
        for (int i = k; i < r; i++)
            modes.push_back({0.0, (Z * svd.matrixV().col(i)).cast<std::complex<double>>()});
        // [0 G; -F -R] (e, v) = w [I 0; 0 M] (e, v)
        const int size = k + r;
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(size, size);
        A.topRightCorner(k, r) = G;
        A.bottomLeftCorner(r, k) = -F;
        A.bottomRightCorner(r, r) = -Rr;
        std::vector<std::pair<std::complex<double>, int>> roots;  // eigenvalue, column of V
        Eigen::MatrixXcd V;
        const std::runtime_error failed("modal analysis: the eigenvalue solution did not converge");
        Eigen::FullPivLU<Eigen::MatrixXd> mass(Mr);
        if (mass.isInvertible()) {
            A.bottomRows(r) = mass.solve(Eigen::MatrixXd(A.bottomRows(r)));
            Eigen::EigenSolver<Eigen::MatrixXd> es(A, true);
            if (es.info() != Eigen::Success)
                throw failed;
            V = es.eigenvectors();
            for (int i = 0; i < size; i++)
                roots.push_back({es.eigenvalues()(i), i});
        } else {
            // massless motions: generalized problem, dropping its infinite eigenvalues
            Eigen::MatrixXd B = Eigen::MatrixXd::Identity(size, size);
            B.bottomRightCorner(r, r) = Mr;
            Eigen::GeneralizedEigenSolver<Eigen::MatrixXd> ges(A, B, true);
            if (ges.info() != Eigen::Success)
                throw failed;
            V = ges.eigenvectors();
            for (int i = 0; i < size; i++)
                if (std::abs(ges.betas()(i)) > 1e-12 * std::max(1.0, std::abs(ges.alphas()(i))))
                    roots.push_back({ges.alphas()(i) / ges.betas()(i), i});
        }
        std::sort(roots.begin(), roots.end(),
                  [](const auto& a, const auto& b) { return std::abs(a.first) < std::abs(b.first); });
        const double zero = roots.empty() ? 0.0 : 1e-6 * std::max(1.0, std::abs(roots.back().first));
        int rigid = r - k;  // zero roots left over: the velocities of undamped rigid-body modes
        for (auto& e : roots) {
            const std::complex<double> w = e.first;
            if (rigid > 0 && std::abs(w) <= zero) {
                rigid--;
                continue;
            }
            if (RepeatedRoot(w, damped))
                continue;
            Eigen::VectorXcd v = V.col(e.second).tail(r);
            modes.push_back({w, Z.cast<std::complex<double>>() * (v / w)});
        }
    }
    StoreModes(modes, n, nmodes, damped, eigvects, freq, zeta);
}

// Frequency scale [rad/s] of a model from the sums of its stiffness and mass diagonals. The
// iterative solvers shift by a small fraction of it: Chrono's fixed shift (1e-5 Hz) sits on the zero
// eigenvalue of a rigid-body motion, which made stiff free models fail or return wrong frequencies.
static double ModalFrequencyScale(double stiffness, double mass) {
    return mass > 0 ? std::sqrt(std::abs(stiffness) / mass) : 0.0;
}

// Large damped models: the state-space problem of chrono::modal::ChModalSolverDamped. That class
// counts both members of a conjugate pair as requested modes (about half the modes come back) and
// merges repeated frequencies, so the roots are requested and selected here.
static void IterativeDampedModes(ChAssembly& assembly, int nmodes, int free, bool verbose,
                                 ChMatrixDynamic<std::complex<double>>& eigvects, ChVectorDynamic<double>& freq,
                                 ChVectorDynamic<double>& zeta) {
    ModalDescriptor d(assembly);
    const int n = d.n, size = 2 * d.n + d.m;
    ChSparseMatrix A(size, size), B(size, size);
    // A = [0 I 0; -K -R -Cq'; -Cq 0 0],  B = [I 0 0; 0 M 0; 0 0 0]
    auto build = [&](ChSparseMatrix& As, ChSparseMatrix& Bs) {
        assembly.LoadKRMMatrices(-1.0, 0.0, 0.0);
        d.desc.SetMassFactor(0.0);
        d.desc.PasteMassKRMMatrixInto(As, n, 0);
        assembly.LoadKRMMatrices(0.0, -1.0, 0.0);
        d.desc.SetMassFactor(0.0);
        d.desc.PasteMassKRMMatrixInto(As, n, n);
        assembly.LoadKRMMatrices(0.0, 0.0, 1.0);
        d.desc.SetMassFactor(1.0);
        d.desc.PasteMassKRMMatrixInto(Bs, n, n);
        assembly.LoadConstraintJacobians();
        d.desc.PasteConstraintsJacobianMatrixInto(As, 2 * n, 0);
        d.desc.PasteConstraintsJacobianMatrixTransposedInto(As, n, 2 * n);
        for (int i = 0; i < n; i++) {
            As.SetElement(i, i + n, 1.0);
            Bs.SetElement(i, i, 1.0);
        }
    };
    ChSparsityPatternLearner A_spl(size, size), B_spl(size, size);
    build(A_spl, B_spl);
    A_spl.Apply(A);
    B_spl.Apply(B);
    A.setZeroValues();
    B.setZeroValues();
    build(A, B);
    // Frequency-balanced state scaling (omega_s, s_M):
    // With dimensionless eigenvalue lambda_tilde = lambda / omega_s and scaled velocity v_tilde = v / omega_s,
    // the generalized eigenproblem A_tilde * [q; v_tilde; mu_tilde] = lambda_tilde * B_tilde * [q; v_tilde; mu_tilde]
    // has blocks A_tilde_12 = s_M * I, B_tilde_11 = s_M * I, A_tilde_21 = -K / omega_s^2, A_tilde_22 = -R / omega_s,
    // B_tilde_22 = M, and constraint rows/cols scaled to -c_scale * Cq so all blocks share O(s_M) magnitude.
    double stiff_sum = 0.0;
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (it.row() >= n && it.row() < 2 * n && it.col() == it.row() - n)
                stiff_sum -= it.value();
    double mass = 0.0;
    for (int k = 0; k < B.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(B, k); it; ++it)
            if (it.row() >= n && it.row() < 2 * n && it.col() == it.row())
                mass += it.value();
    const double scale = ModalFrequencyScale(stiff_sum, mass);
    const double omega_s = scale > 0.0 ? scale : 1.0;
    const double s_M = (n > 0 && mass > 0.0) ? (mass / n) : 1.0;
    const double inv_w = 1.0 / omega_s;
    const double inv_w2 = inv_w * inv_w;
    const double c_scale = mass > 0.0 ? s_M : (n > 0 && stiff_sum != 0.0 ? stiff_sum / n : 1.0);
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it) {
            const int r = (int)it.row(), c = (int)it.col();
            if (r >= 2 * n || c >= 2 * n)
                it.valueRef() *= -c_scale;
            else if (r < n && c >= n)
                it.valueRef() *= s_M;
            else if (r >= n && c < n)
                it.valueRef() *= inv_w2;
            else if (r >= n && c >= n)
                it.valueRef() *= inv_w;
        }
    for (int k = 0; k < B.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(B, k); it; ++it)
            if (it.row() < n && it.col() < n)
                it.valueRef() *= s_M;
    A.makeCompressed();
    B.makeCompressed();
    // redundant constraint rows make the shifted matrix singular: left out (same constrained motions)
    {
        std::vector<int> red = RedundantConstraintRows(A, 2 * n, d.m, 0, n);
        for (int& r : red)
            r += 2 * n;
        if (!red.empty()) {
            A = WithoutRowsCols(A, red, red);
            B = WithoutRowsCols(B, red, red);
        }
    }

    auto factorization = chrono_types::make_shared<ChSolverSparseComplexLU>();
    auto solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>(factorization);
    solver->SetMaxIterations(5000);
    solver->SetVerbose(verbose);
    // two roots per oscillating mode, within the 2·free finite eigenvalues
    const int roots = std::max(1, std::min(2 * nmodes + 2, 2 * free));
    const std::complex<double> shift(-std::max(1e-5 * CH_2PI * inv_w, 1e-5), 0.0);
    std::list<std::pair<int, std::complex<double>>> request{{roots, shift}};
    ChMatrixDynamic<std::complex<double>> ev;
    ChVectorDynamic<std::complex<double>> ew;
    int found = SolveEigenProblem(*solver, A, B, ev, ew, request, false, n);
    found = std::min<int>(found, (int)ew.size());
    for (int i = 0; i < found; i++)
        ew(i) *= omega_s;
    if (ev.rows() >= 2 * n)
        ev.middleRows(n, n) *= omega_s;
    std::vector<ModeShape> modes;
    for (int i = 0; i < found; i++) {
        std::complex<double> w = ew(i);
        if (!std::isfinite(std::abs(w)) || RepeatedRoot(w, true))
            continue;
        const Eigen::VectorXcd x = ev.col(i);
        // A rigid-body motion is a double zero root, returned slightly split: as a conjugate pair
        // (one member left here) or as a mirrored pair of real roots +d, -d, which is one mode.
        auto split = [scale](std::complex<double> v) {
            return std::abs(v) < std::max(1e-2, 1e-6 * scale) && std::abs(v.imag()) <= 1e-3 * std::abs(v);
        };
        if (split(w)) {
            bool merged = false;
            for (auto& mo : modes) {
                if (split(mo.w) && std::abs(mo.w + w) < 0.1 * std::abs(w) &&
                    std::abs(mo.x.dot(x)) > 0.999 * mo.x.norm() * x.norm()) {
                    mo.w = 0;
                    merged = true;
                    break;
                }
            }
            if (merged)
                continue;
        }
        modes.push_back({w, x});
    }
    for (auto& mo : modes)
        if (std::abs(mo.w) < std::max(1e-5, 1e-7 * scale))
            mo.w = 0;  // round-off
    StoreModes(modes, n, nmodes, true, eigvects, freq, zeta);
}

// Large undamped models: -w^2 M x + K x = 0, Cq x = 0, built from the assembly exactly as in
// chrono::modal::ChModalSolverUndamped, solved with Chrono's Krylov-Schur shift-and-invert eigensolver.
static void UndampedSolve(ChAssembly& assembly, int nmodes, bool verbose, ChMatrixDynamic<double>& eigvects,
                          ChVectorDynamic<double>& eigvals) {
    std::shared_ptr<ChSystemDescriptor> descriptor_bkp;
    if (assembly.GetSystem()->GetSystemDescriptor())
        descriptor_bkp = assembly.GetSystem()->GetSystemDescriptor();
    ChSystemDescriptor temp_descriptor;
    temp_descriptor.BeginInsertion();
    assembly.InjectVariables(temp_descriptor);
    assembly.InjectKRMMatrices(temp_descriptor);
    assembly.InjectConstraints(temp_descriptor);
    temp_descriptor.EndInsertion();
    int n_vars = temp_descriptor.CountActiveVariables();
    int n_constr = temp_descriptor.CountActiveConstraints();
    int n = n_vars + n_constr;
    ChSparsityPatternLearner A_spl(n, n), B_spl(n, n);
    BuildUndampedEigenProblemMatrices(assembly, temp_descriptor, A_spl, B_spl, n_vars);
    ChSparseMatrix A(n, n), B(n, n);
    A_spl.Apply(A);
    B_spl.Apply(B);
    A.setZeroValues();
    B.setZeroValues();
    BuildUndampedEigenProblemMatrices(assembly, temp_descriptor, A, B, n_vars);
    // Cq scaling (A contains -K)
    double scaling = 0.0;
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (it.row() < n_vars && it.col() == it.row())
                scaling += it.valueRef();
    double mass = 0.0;
    for (int k = 0; k < B.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(B, k); it; ++it)
            if (it.row() < n_vars && it.col() == it.row())
                mass += it.value();
    const double scale = ModalFrequencyScale(scaling, mass);
    scaling = n_vars > 0 ? -scaling / n_vars : 1.0;
    if (scaling == 0)
        scaling = 1.0;
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (it.row() >= n_vars || it.col() >= n_vars)
                it.valueRef() *= -scaling;
    A.makeCompressed();
    B.makeCompressed();
    // redundant constraint rows make the shifted matrix singular: left out (same constrained motions)
    {
        std::vector<int> red = RedundantConstraintRows(A, n_vars, n_constr, 0, n_vars);
        for (int& r : red)
            r += n_vars;
        if (!red.empty()) {
            A = WithoutRowsCols(A, red, red);
            B = WithoutRowsCols(B, red, red);
        }
    }
    auto solver = chrono_types::make_shared<ChGeneralizedEigenSolverLanczos>();
    solver->SetMaxIterations(5000);
    solver->SetVerbose(verbose);
    int nm = std::max(1, std::min(nmodes, n_vars - 1));
    const double shift = std::min(-std::pow(CH_2PI * 1e-5, 2), -std::pow(1e-5 * scale, 2));
    std::list<std::pair<int, double>> req{{nm, shift}};
    ChMatrixDynamic<double> ev;
    ChVectorDynamic<double> ew;
    int found = SolveEigenProblem(*solver, A, B, ev, ew, req, false, n_vars);
    found = std::min<int>(found, (int)ew.size());
    std::vector<int> idx(found);
    for (int i = 0; i < found; i++)
        idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return std::abs(ew(a)) < std::abs(ew(b)); });
    eigvals.resize(found);
    eigvects.resize(ev.rows(), found);
    for (int i = 0; i < found; i++) {
        // rigid-body motions come out at round-off level
        eigvals(i) = std::abs(ew(idx[i])) < std::pow(1e-7 * scale, 2) ? 0.0 : ew(idx[i]);
        eigvects.col(i) = ev.col(idx[i]);
    }
    if (descriptor_bkp) {
        assembly.GetSystem()->SetSystemDescriptor(descriptor_bkp);
        assembly.Setup();
    }
}

extern "C" {

int omp_modal_solve(OmpSys* s, int nmodes, int damped, double* freq, double* damping_ratio) {
    OMP_TRY
    StiffenSprings(s);
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    ReleaseFreeStops stops(s);
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());

    s->x0.setZero(assembly.GetNumCoordsPosLevel(), nullptr);
    ChStateDelta dummy;
    dummy.setZero(assembly.GetNumCoordsVelLevel(), nullptr);
    double t;
    assembly.IntStateGather(0, s->x0, 0, dummy, t);
    s->have_x0 = true;

    // Some elements (e.g. ChElementShellReissner4) cache their tangent stiffness while computing
    // internal forces: evaluate the force residual once so K is available to the eigen solver.
    {
        ChVectorDynamic<> R(assembly.GetNumCoordsVelLevel());
        R.setZero();
        assembly.IntLoadResidual_F(0, R, 1.0);
    }

    ChVectorDynamic<double> f;
    ChVectorDynamic<double> zeta;
    bool verbose = std::getenv("OMP_MODAL_VERBOSE") != nullptr;
    int free = 0;
    if (UseDenseModes(assembly, nmodes, damped != 0, free)) {
        DenseModes(assembly, nmodes, damped != 0, s->eigvects, f, zeta);
    } else if (damped) {
        IterativeDampedModes(assembly, nmodes, free, verbose, s->eigvects, f, zeta);
    } else {
        // Same steps as ChModalSolverUndamped::Solve(assembly, ...), but without merging repeated
        // eigenvalues ("uniquify"), so that degenerate pairs (e.g. symmetric bending) are both kept.
        ChMatrixDynamic<double> ev;
        ChVectorDynamic<double> eigvals;
        UndampedSolve(assembly, std::max(1, std::min(nmodes, free)), verbose, ev, eigvals);
        f.resize(eigvals.size());
        for (int i = 0; i < eigvals.size(); i++)
            f(i) = ChGeneralizedEigenSolverSym::GetNaturalFrequency(eigvals(i));
        s->eigvects = ev.cast<std::complex<double>>();
        zeta.setZero(f.size());
    }
    int n = (int)std::min<Eigen::Index>(f.size(), nmodes);
    for (int i = 0; i < n; i++) {
        freq[i] = f(i);
        damping_ratio[i] = i < zeta.size() ? zeta(i) : 0.0;
    }
    return n;
    OMP_CATCH(-1)
}

// Effective modal masses of the last modal solution (call right after omp_modal_solve): out[0..3] the
// translating mass rᵀ·M·r along x, y, z, then for every mode k out[3 + 3k + j] = (φᴴ·M·r_j)² / (φᴴ·M·φ),
// with r_j the unit rigid translation along axis j of the free bodies and FE nodes. Returns the number
// of modes, or 0 when not available (Chrono::Modal reduced parts, no solution).
int omp_modal_effective_mass(OmpSys* s, double* out, int max) {
    try {
        if (s->eigvects.cols() == 0 || max < 3)
            return 0;
        // Chrono::Modal-reduced parts: their internal nodes are replaced by modal coordinates. A rigid
        // translation of the boundary nodes with zero modal coordinates is a rigid translation of the whole
        // part (Craig-Bampton: static constraint modes reproduce rigid motion), so r has zeros on the modal
        // coordinates and the internal nodes are skipped.
        std::set<ChNodeFEAbase*> internal;
        for (auto& mm : s->modal)
            if (mm.internal)
                for (auto& n : mm.internal->GetNodes())
                    internal.insert(n.get());
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        int nv = (int)assembly.GetNumCoordsVelLevel();
        s->sys.DescriptorPrepareInject();
        auto desc = s->sys.GetSystemDescriptor();
        int nvar = (int)desc->CountActiveVariables();
        if (nvar != nv || s->eigvects.rows() < nv)
            return 0;
        s->sys.LoadKRMMatrices(0, 0, 1);
        desc->SetMassFactor(1);
        ChSparsityPatternLearner spl(nvar, nvar);
        desc->PasteMassKRMMatrixInto(spl);
        ChSparseMatrix M(nvar, nvar);
        spl.Apply(M);
        M.setZeroValues();
        desc->PasteMassKRMMatrixInto(M);
        // rigid translation influence vectors (velocity-level coordinates start with x y z for bodies and nodes)
        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nv, 3);
        auto mark = [&](ChVariables& v) {
            if (!v.IsActive())
                return;
            int o = (int)v.GetOffset();
            if (o >= 0 && o + 3 <= nv)
                for (int j = 0; j < 3; j++)
                    R(o + j, j) = 1.0;
        };
        for (auto& b : s->bodies)
            if (!b->IsFixed())
                mark(b->Variables());
        for (auto& nb : s->nodes) {
            if (nb->IsFixed() || internal.count(nb.get()))
                continue;
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
                mark(nr->Variables());
            else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb))
                mark(nx->Variables());
        }
        Eigen::MatrixXd MR = M * R;
        for (int j = 0; j < 3; j++)
            out[j] = R.col(j).dot(MR.col(j));
        int nm = (int)std::min<Eigen::Index>(s->eigvects.cols(), (max - 3) / 3);
        for (int k = 0; k < nm; k++) {
            Eigen::VectorXcd phi = s->eigvects.col(k).head(nv);
            Eigen::VectorXcd Mphi = M * phi;
            double mk = std::abs(phi.dot(Mphi));  // φᴴ M φ
            for (int j = 0; j < 3; j++) {
                double l = std::abs(phi.dot(MR.col(j).cast<std::complex<double>>()));
                out[3 + 3 * k + j] = mk > 0 ? l * l / mk : 0.0;
            }
        }
        return nm;
    } catch (...) {
        return 0;
    }
}

// Generalized masses u^T M u of the modes of the last modal solution, for the shapes u = Re(phi) / max|phi|
// that omp_modal_show displaces by `amplitude`. Returns the number of modes, or 0 when not available.
int omp_modal_generalized_mass(OmpSys* s, double* out, int max) {
    try {
        if (s->eigvects.cols() == 0 || max < 1)
            return 0;
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        int nv = (int)assembly.GetNumCoordsVelLevel();
        s->sys.DescriptorPrepareInject();
        auto desc = s->sys.GetSystemDescriptor();
        int nvar = (int)desc->CountActiveVariables();
        if (nvar != nv || s->eigvects.rows() < nv)
            return 0;
        s->sys.LoadKRMMatrices(0, 0, 1);
        desc->SetMassFactor(1);
        ChSparsityPatternLearner spl(nvar, nvar);
        desc->PasteMassKRMMatrixInto(spl);
        ChSparseMatrix M(nvar, nvar);
        spl.Apply(M);
        M.setZeroValues();
        desc->PasteMassKRMMatrixInto(M);
        int nm = (int)std::min<Eigen::Index>(s->eigvects.cols(), max);
        ChMatrixDynamic<double> U(nv, nm);
        for (int k = 0; k < nm; k++) {
            double vmax = 0;
            for (int i = 0; i < nv; i++)
                vmax = std::max(vmax, std::abs(s->eigvects(i, k)));
            if (vmax <= 0)
                vmax = 1;
            U.col(k) = s->eigvects.col(k).head(nv).real() / vmax;
        }
        ChVectorDynamic<double> masses;
        ChModalAnalysis::ComputeModalMasses(M, U, masses);
        for (int k = 0; k < nm; k++)
            out[k] = masses(k);
        return nm;
    } catch (...) {
        return 0;
    }
}

int omp_modal_show(OmpSys* s, int mode, double amplitude, double phase) {
    OMP_TRY
    s->lin.on = false;  // the mode shape moves the nodes away from the linear static state
    if (!s->have_x0 || mode < 0 || mode >= s->eigvects.cols())
        throw std::runtime_error("no modal solution");
    auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
    int nv = (int)assembly.GetNumCoordsVelLevel();
    std::complex<double> rot(std::cos(phase), std::sin(phase));
    ChStateDelta dx;
    dx.setZero(nv, nullptr);
    double vmax = 0;
    for (int i = 0; i < nv && i < s->eigvects.rows(); i++)
        vmax = std::max(vmax, std::abs(s->eigvects(i, mode)));
    if (vmax <= 0)
        vmax = 1;
    for (int i = 0; i < nv && i < s->eigvects.rows(); i++)
        dx(i) = amplitude * (s->eigvects(i, mode) * rot).real() / vmax;
    ChState x;
    x.setZero(assembly.GetNumCoordsPosLevel(), nullptr);
    assembly.IntStateIncrement(0, x, s->x0, 0, dx);
    ChStateDelta v;
    v.setZero(nv, nullptr);
    assembly.IntStateScatter(0, x, 0, v, s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    assembly.Update(s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    return 0;
    OMP_CATCH(-1)
}


}  // extern "C"

struct OmpFreqJob {
    using C = std::complex<double>;
    using SpC = Eigen::SparseMatrix<C, Eigen::ColMajor>;
    int n = 0, m = 0;
    double eta = 0, kscale = 1;
    std::vector<Eigen::Triplet<double>> tK, tM, tR, tC;
    std::vector<double> freqs, omega;
    Eigen::VectorXcd rhs;
    // Per-worker SparseLU instances persisted across omp_freq_solve chunks so symbolic analysis runs once per worker.
    struct WorkerLU {
        Eigen::SparseLU<SpC, Eigen::COLAMDOrdering<int>> lu;
        bool analyzed = false;
    };
    std::vector<std::unique_ptr<WorkerLU>> workers;
    SpC kkt(double w) const {
        std::vector<Eigen::Triplet<C>> t;
        t.reserve(tK.size() + tM.size() + tR.size() + 2 * tC.size() + n + m);
        for (auto& e : tK)
            t.emplace_back(e.row(), e.col(), C(e.value(), e.value() * eta));
        for (auto& e : tM)
            t.emplace_back(e.row(), e.col(), C(-w * w * e.value(), 0));
        for (auto& e : tR)
            t.emplace_back(e.row(), e.col(), C(0, w * e.value()));
        for (auto& e : tC) {
            t.emplace_back(e.row(), e.col(), C(kscale * e.value(), 0));
            t.emplace_back(e.col(), e.row(), C(kscale * e.value(), 0));
        }
        // explicit zeros keep the pattern identical at every frequency (and give a diagonal entry)
        for (int i = 0; i < n + m; i++)
            t.emplace_back(i, i, C(0, 0));
        SpC A(n + m, n + m);
        A.setFromTriplets(t.begin(), t.end());
        A.makeCompressed();
        return A;
    }
};

extern "C" {

int omp_freq_prepare(OmpSys* s, const double* freqs, int nf, double eta) {
    OMP_TRY
    if (s->multicore)
        throw std::runtime_error("the frequency-domain study needs the standard Chrono system (Run Setup → Multicore: Off)");
    double t_orig = s->sys.GetChTime();
    StiffenSprings(s);
    s->ApplyTimeLoads(t_orig);
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    ReleaseFreeStops stops(s);
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
    int nv = (int)assembly.GetNumCoordsVelLevel();
    s->x0.setZero(assembly.GetNumCoordsPosLevel(), nullptr);
    ChStateDelta v0;
    v0.setZero(nv, nullptr);
    double tt;
    assembly.IntStateGather(0, s->x0, 0, v0, tt);
    s->have_x0 = true;

    // harmonic load vector: during the frequency study every load is A·sin(2πt + φ), so
    // F_re = A cos φ = (R(1/4) − R(3/4)) / 2 and F_im = A sin φ = (R(0) − R(1/2)) / 2; all other
    // forces (gravity, internal forces) cancel in the differences
    auto residual = [&](double t) {
        s->sys.SetChTime(t);
        s->ApplyTimeLoads(t);
        assembly.Update(t, UpdateFlags::UPDATE_ALL);
        ChVectorDynamic<> R(nv);
        R.setZero();
        assembly.IntLoadResidual_F(0, R, 1.0);
        return R;
    };
    ChVectorDynamic<> r0 = residual(0.0), r1 = residual(0.25), r2 = residual(0.5), r3 = residual(0.75);
    s->sys.SetChTime(t_orig);
    s->ApplyTimeLoads(t_orig);
    assembly.Update(t_orig, UpdateFlags::UPDATE_ALL);
    Eigen::VectorXcd F(nv);
    for (int i = 0; i < nv; i++)
        F(i) = std::complex<double>(0.5 * (r1(i) - r3(i)), 0.5 * (r0(i) - r2(i)));

    // linearized matrices at the current state. (ChSystem::GetMassMatrix & co. insert entries one
    // by one into an unreserved sparse matrix, which is quadratic in the size of 3D FE models:
    // learn the sparsity pattern first, as the modal solver does.)
    s->sys.DescriptorPrepareInject();
    auto desc = s->sys.GetSystemDescriptor();
    int nvar = (int)desc->CountActiveVariables(), ncon = (int)desc->CountActiveConstraints();
    auto krm = [&](double kf, double rf, double mf, ChSparseMatrix& out) {
        s->sys.LoadKRMMatrices(kf, rf, mf);
        desc->SetMassFactor(mf);
        ChSparsityPatternLearner spl(nvar, nvar);
        desc->PasteMassKRMMatrixInto(spl);
        out.resize(nvar, nvar);
        spl.Apply(out);
        out.setZeroValues();
        desc->PasteMassKRMMatrixInto(out);
    };
    ChSparseMatrix M, K, Rd, Cq;
    krm(0, 0, 1, M);
    krm(1, 0, 0, K);
    krm(0, 1, 0, Rd);
    {
        s->sys.LoadConstraintJacobians();
        ChSparsityPatternLearner spl(ncon, nvar);
        desc->PasteConstraintsJacobianMatrixInto(spl);
        Cq.resize(ncon, nvar);
        spl.Apply(Cq);
        Cq.setZeroValues();
        desc->PasteConstraintsJacobianMatrixInto(Cq);
    }
    // redundant constraint rows (e.g. a direction supported twice) would make the matrix singular at
    // every frequency: left out (the displacements are the same; the multipliers are not used)
    {
        std::vector<int> red = RedundantConstraintRows(Cq, 0, (int)Cq.rows(), 0, nvar);
        if (!red.empty())
            Cq = WithoutRowsCols(Cq, red, {});
    }
    int n = (int)M.rows(), m = (int)Cq.rows();
    if (n != nv)
        throw std::runtime_error("frequency response: inconsistent number of DOF (" + std::to_string(n) + " vs " + std::to_string(nv) + ")");
    // constraint rows scaled to the stiffness level (conditioning), as in the modal solve
    double kscale = 0;
    for (int i = 0; i < n; i++)
        kscale += std::abs(K.coeff(i, i)) + std::abs(M.coeff(i, i));
    kscale = n > 0 && kscale > 0 ? kscale / n : 1.0;
    auto job = std::make_shared<OmpFreqJob>();
    auto add = [&](const ChSparseMatrix& A, int r0_, int c0_, std::vector<Eigen::Triplet<double>>& out) {
        for (int k = 0; k < A.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
                out.emplace_back(r0_ + (int)it.row(), c0_ + (int)it.col(), it.value());
    };
    add(K, 0, 0, job->tK);
    add(M, 0, 0, job->tM);
    add(Rd, 0, 0, job->tR);
    add(Cq, n, 0, job->tC);
    job->n = n;
    job->m = m;
    job->eta = eta;
    job->kscale = kscale;
    job->freqs.assign(freqs, freqs + nf);
    job->omega.resize(nf);
    for (int k = 0; k < nf; k++)
        job->omega[k] = 2.0 * CH_PI * freqs[k];
    job->rhs = Eigen::VectorXcd::Zero(n + m);
    job->rhs.head(n) = F;
    s->eigvects.resize(n, nf);
    s->eigvects.setZero();
    s->resp_omega = job->omega;
    s->freq_job = job;
    return n;
    OMP_CATCH(-1)
}

int omp_freq_solve(OmpSys* s, int k0, int k1) {
    OMP_TRY
    auto job = s->freq_job;
    if (!job)
        throw std::runtime_error("no frequency response prepared");
    int nf = (int)job->omega.size();
    k0 = std::max(0, k0);
    k1 = std::min(k1, nf);
    int cnt = k1 - k0;
    if (cnt <= 0)
        return 0;
    using SpC = OmpFreqJob::SpC;
    int n = job->n;
    // frequencies are independent: solve them in parallel within this system's thread budget,
    // each worker reusing its SparseLU symbolic factorization across frequencies and across chunks
    const int max_threads = std::max(1, s->threads);
    const int nthreads = std::max(1, std::min<int>(cnt, max_threads));
    while ((int)job->workers.size() < nthreads)
        job->workers.push_back(std::make_unique<OmpFreqJob::WorkerLU>());
    std::vector<std::string> errors(nthreads);
    auto run_worker = [&](int th) {
        try {
            auto& w = *job->workers[(size_t)th];
            for (int k = k0 + th; k < k1; k += nthreads) {
                if (s->Cancelled())
                    return;
                SpC A = job->kkt(job->omega[k]);
                if (!w.analyzed) {
                    w.lu.analyzePattern(A);
                    w.analyzed = true;
                }
                w.lu.factorize(A);
                if (w.lu.info() != Eigen::Success)
                    throw std::runtime_error("the linearized system is singular at " + std::to_string(job->freqs[k]) +
                                             " Hz (a motion that no support, spring, mass or damping resists, e.g. a "
                                             "free rigid-body motion at 0 Hz)");
                Eigen::VectorXcd x = w.lu.solve(job->rhs);
                for (int i = 0; i < n; i++)
                    s->eigvects(i, k) = x(i);
            }
        } catch (const std::exception& e) {
            errors[th] = e.what();
        } catch (...) {
            errors[th] = "unknown error in omp_freq_solve";
        }
    };
    if (nthreads == 1) {
        run_worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t)nthreads);
        for (int th = 0; th < nthreads; th++)
            pool.emplace_back(run_worker, th);
        for (auto& t : pool)
            t.join();
    }
    if (s->Cancelled())
        throw std::runtime_error("stopped by user");
    for (auto& e : errors)
        if (!e.empty())
            throw std::runtime_error(e);
    return 0;
    OMP_CATCH(-1)
}

int omp_freq_response(OmpSys* s, const double* freqs, int nf, double eta) {
    int n = omp_freq_prepare(s, freqs, nf, eta);
    if (n < 0)
        return n;
    int r = omp_freq_solve(s, 0, nf);
    return r < 0 ? r : n;
}

int omp_freq_show(OmpSys* s, int k, double phase, double scale) {
    OMP_TRY
    s->lin.on = false;
    if (!s->have_x0 || k < 0 || k >= s->eigvects.cols() || k >= (int)s->resp_omega.size())
        throw std::runtime_error("no frequency response");
    auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
    int nv = (int)assembly.GetNumCoordsVelLevel();
    std::complex<double> rot(std::cos(phase), std::sin(phase));
    std::complex<double> iw(0, s->resp_omega[k]);
    ChStateDelta dx, v;
    dx.setZero(nv, nullptr);
    v.setZero(nv, nullptr);
    for (int i = 0; i < nv && i < s->eigvects.rows(); i++) {
        dx(i) = scale * (s->eigvects(i, k) * rot).real();
        v(i) = scale * (iw * s->eigvects(i, k) * rot).real();
    }
    ChState x;
    x.setZero(assembly.GetNumCoordsPosLevel(), nullptr);
    assembly.IntStateIncrement(0, x, s->x0, 0, dx);
    assembly.IntStateScatter(0, x, 0, v, s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    assembly.Update(s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    return 0;
    OMP_CATCH(-1)
}

double omp_freq_maxabs(OmpSys* s, int k) {
    if (!s)
        return 0.0;
    return omp_guarded(s, 0.0, [&]() -> double {
        if (k < 0 || k >= s->eigvects.cols())
            return 0.0;
        double m = 0.0;
        for (int i = 0; i < s->eigvects.rows(); i++)
            m = std::max(m, std::abs(s->eigvects(i, k)));
        return m;
    });
}

void omp_modal_restore(OmpSys* s) {
    if (!s->have_x0)
        return;
    s->lin.on = false;
    try {
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        ChStateDelta v;
        v.setZero(assembly.GetNumCoordsVelLevel(), nullptr);
        assembly.IntStateScatter(0, s->x0, 0, v, s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
        assembly.Update(s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    } catch (...) {
    }
}

}  // extern "C"

// ----------------------------------------------------------------- buckling and arc-length statics

// Preparation shared by the buckling and arc-length analyses (as for a static analysis)
static void PrepareStatics(OmpSys* s) {
    s->lin.on = false;
    s->load_scale = 1.0;
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    StiffenSprings(s);
    if (s->sys.GetSolver()->IsIterative())
        throw std::runtime_error("this analysis needs a direct linear solver (SparseQR, SparseLU, Pardiso or MUMPS)");
}

// Loads of an arc-length analysis: the load functions and gravity scaled by the load factor; the converged points of
// the path are stored for omp_arclength_show
class OmpArcLengthLoads : public ChStaticArcLengthAnalysis::LoadCallback {
  public:
    explicit OmpArcLengthLoads(OmpSys* sys) : s(sys) {}
    void OnLoadScaling(double load_factor) override {
        s->load_scale = load_factor;
        s->ApplyTimeLoads(s->sys.GetChTime());
        s->sys.SetGravitationalAcceleration(s->path_g0 * load_factor);
    }
    void OnStepConverged(double load_factor, int step, ChStaticArcLengthAnalysis* analysis) override {
        if (s->Cancelled())
            throw std::runtime_error("stopped");
        ChState x(s->sys.GetNumCoordsPosLevel(), &s->sys);
        ChStateDelta v(s->sys.GetNumCoordsVelLevel(), &s->sys);
        double t;
        s->sys.StateGather(x, v, t);
        ChVectorDynamic<> L(s->sys.GetNumConstraints());
        s->sys.StateGatherReactions(L);
        s->path_lambda.push_back(load_factor);
        s->path_x.push_back(x);
        s->path_L.push_back(L);
    }

  private:
    OmpSys* s;
};

extern "C" {

int omp_buckling_solve(OmpSys* s, int nmodes, double* load_factors) {
    OMP_TRY
    if (!s->limits.empty())
        throw std::runtime_error("the buckling analysis does not support joint limits (one-sided stops)");
    PrepareStatics(s);
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    s->sys.DescriptorPrepareInject();
    auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
    // Some elements (e.g. ChElementShellReissner4) cache their tangent stiffness while computing internal forces
    auto residual = [&]() {
        ChVectorDynamic<> R(assembly.GetNumCoordsVelLevel());
        R.setZero();
        assembly.IntLoadResidual_F(0, R, 1.0);
    };
    residual();
    // stiffness at the reference state, linear static analysis under the applied (reference) loads, stiffness at the
    // pre-buckling state: their difference is the stress stiffness of the reference loads
    ChSparseMatrix K0, K1, Cq;
    s->sys.GetStiffnessMatrix(K0);
    bool ok = s->sys.DoStaticLinear();
    CheckFreeMotion(s);
    if (!ok)
        throw std::runtime_error("the pre-buckling static analysis failed");
    residual();
    s->sys.GetStiffnessMatrix(K1);
    s->sys.GetConstraintJacobianMatrix(Cq);
    if (K1.rows() != K0.rows())
        throw std::runtime_error("the number of unknowns changed in the pre-buckling static analysis");
    // redundant constraint rows make the shifted matrix singular: left out (same constrained motions)
    std::vector<int> red = RedundantConstraintRows(Cq, 0, (int)Cq.rows(), 0, (int)Cq.cols());
    if (!red.empty())
        Cq = WithoutRowsCols(Cq, red, std::vector<int>());
    ChSparseMatrix Ks = K1 - K0;
    if (!(Ks.norm() > 0))
        throw std::runtime_error(
            "the loads do not stress any element with a geometric stiffness (beams, shells, bars, springs): no buckling");
    // Krylov-Schur needs a subspace smaller than the problem
    int n_eig = (int)(K0.rows() + Cq.rows());
    int nm = std::max(1, std::min(nmodes, (n_eig - 2) / 2));
    ChBucklingAnalysis buckling(nm);
    buckling.GetEigenSolver()->SetMaxIterations(5000);
    ChMatrixDynamic<> modes;
    ChVectorDynamic<> lf;
    int found = buckling.Solve(K0, Ks, Cq, modes, lf);
    // mode shapes are shown about the pre-buckling state (omp_modal_show)
    s->eigvects = modes.cast<std::complex<double>>();
    s->x0.setZero(assembly.GetNumCoordsPosLevel(), nullptr);
    ChStateDelta dummy;
    dummy.setZero(assembly.GetNumCoordsVelLevel(), nullptr);
    double t;
    assembly.IntStateGather(0, s->x0, 0, dummy, t);
    s->have_x0 = true;
    int n = std::min(found, nmodes);
    for (int i = 0; i < n; i++)
        load_factors[i] = lf(i);
    return n;
    OMP_CATCH(-1)
}

int omp_arclength_solve(OmpSys* s, int max_steps, double dlambda0, double lambda_end, double* lambdas, int max_points) {
    OMP_TRY
    if (!s->limits.empty())
        throw std::runtime_error("the arc-length continuation does not support joint limits (one-sided stops)");
    // unscaled gravity: a previous path (or omp_arclength_show) leaves it scaled by its last load factor
    s->path_g0 = s->load_scale != 0.0 ? s->sys.GetGravitationalAcceleration() / s->load_scale
                                      : s->sys.GetGravitationalAcceleration();
    s->path_lambda.clear();
    s->path_x.clear();
    s->path_L.clear();
    PrepareStatics(s);
    ChStaticArcLengthAnalysis analysis;
    analysis.SetLoadCallback(chrono_types::make_shared<OmpArcLengthLoads>(s));
    analysis.SetMaxSteps(std::max(1, max_steps));
    analysis.SetFinalLoadFactor(lambda_end);
    analysis.SetInitialLoadFactorIncrement(dlambda0 != 0 ? dlambda0 : 0.1);
    analysis.SetCorrectionTolerance(1e-6, 1e-10);
    analysis.SetMaxIterations(25);
    s->sys.DoStaticAnalysis(analysis);
    CheckFreeMotion(s);
    if (s->path_lambda.empty())
        throw std::runtime_error("arc-length continuation: no equilibrium at load factor 0 (unscaled loads)");
    int n = (int)std::min<size_t>(s->path_lambda.size(), (size_t)std::max(0, max_points));
    for (int i = 0; i < n; i++)
        lambdas[i] = s->path_lambda[i];
    return n;
    OMP_CATCH(-1)
}

int omp_arclength_show(OmpSys* s, int k) {
    OMP_TRY
    if (k < 0 || k >= (int)s->path_x.size())
        throw std::runtime_error("no such point of the equilibrium path");
    s->lin.on = false;
    double lf = s->path_lambda[k];
    s->load_scale = lf;
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->sys.SetGravitationalAcceleration(s->path_g0 * lf);
    ChStateDelta v(s->sys.GetNumCoordsVelLevel(), &s->sys);
    v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
    s->sys.StateScatter(s->path_x[k], v, s->sys.GetChTime(), UpdateFlags::UPDATE_ALL);
    if (s->path_L[k].size() == (Eigen::Index)s->sys.GetNumConstraints())
        s->sys.StateScatterReactions(s->path_L[k]);
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

