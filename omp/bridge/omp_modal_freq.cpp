// =============================================================================
// omp_modal_freq — undamped/damped modal analysis, frequency response
// (omp_freq_prepare/solve/response/show/maxabs), linear buckling, and
// arc-length static continuation.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <Eigen/OrderingMethods>
#include <Eigen/SparseLU>

#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/fea/ChElementGeneric.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/physics/ChBucklingAnalysis.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkMate.h"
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

// Builds skew-symmetric Coriolis/gyroscopic matrix G(Omega) and centrifugal spin-softening matrix
// K_spin(Omega) in the rotating frame (exact for 3D bodies and FE translational/rotational DOFs):
//   M q_ddot + (R + G(Omega)) q_dot + (K + K_spin(Omega)) q = 0
// Translational 3x3 blocks M_ij:
//   G_ij = 2 * M_ij * [Omega]_x,   K_spin_ij = -M_ij * (|Omega|^2 I_3 - Omega Omega^T)
// Rotational 3x3 diagonal blocks I_loc (with Omega_l = R_mat^T Omega):
//   G_rot = I_loc [Omega_l]_x + [Omega_l]_x I_loc - [I_loc Omega_l]_x
//   K_rot = ([Omega_l]_x I_loc - [I_loc Omega_l]_x) [Omega_l]_x
static Eigen::Matrix3d Skew3(const ChVector3d& w) {
    Eigen::Matrix3d S;
    S << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
        -w.y(), w.x(), 0.0;
    return S;
}

static void BuildSpinMatrices(OmpSys* s,
                              const ChSparseMatrix& M,
                              const ChVector3d& omega,
                              Eigen::MatrixXd* G_dense,
                              Eigen::MatrixXd* Kspin_dense,
                              ChSparseMatrix* G_sparse,
                              ChSparseMatrix* Kspin_sparse) {
    const int n = (int)M.rows();
    if (G_dense)
        G_dense->setZero(n, n);
    if (Kspin_dense)
        Kspin_dense->setZero(n, n);
    if (omega.Length2() == 0.0 || n <= 0) {
        if (G_sparse)
            G_sparse->resize(n, n);
        if (Kspin_sparse)
            Kspin_sparse->resize(n, n);
        return;
    }

    std::set<ChNodeFEAbase*> internal;
    if (s) {
        for (auto& mm : s->modal)
            if (mm.internal)
                for (auto& nd : mm.internal->GetNodes())
                    internal.insert(nd.get());
    }

    // Map velocity offset -> start of translational 3-DOF block (0..nv-3).
    std::vector<int> trans_base((size_t)n, -1);
    struct RotBlock {
        int off;
        ChMatrix33<> Rmat;
    };
    std::vector<RotBlock> rot_blocks;

    auto reg_trans = [&](ChVariables& v) {
        if (!v.IsActive())
            return;
        const int o = (int)v.GetOffset();
        if (o >= 0 && o + 3 <= n) {
            trans_base[(size_t)o] = o;
            trans_base[(size_t)(o + 1)] = o;
            trans_base[(size_t)(o + 2)] = o;
        }
    };

    if (s) {
        for (auto& b : s->bodies) {
            if (!b || b->IsFixed() || !b->Variables().IsActive())
                continue;
            reg_trans(b->Variables());
            const int o = (int)b->Variables().GetOffset();
            if (b->Variables().GetDOF() >= 6 && o >= 0 && o + 6 <= n)
                rot_blocks.push_back({o + 3, b->GetRotMat()});
        }
        for (auto& nb : s->nodes) {
            if (!nb || nb->IsFixed() || internal.count(nb.get()))
                continue;
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
                if (!nr->Variables().IsActive())
                    continue;
                reg_trans(nr->Variables());
                const int o = (int)nr->Variables().GetOffset();
                if (nr->Variables().GetDOF() >= 6 && o >= 0 && o + 6 <= n)
                    rot_blocks.push_back({o + 3, nr->GetRotMat()});
            } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
                reg_trans(nx->Variables());
            }
        }
        for (auto& ms : s->mp) {
            if (!ms.df)
                continue;
            for (auto& nd : ms.nodes) {
                if (!nd)
                    continue;
                auto& data = ms.df->NodeData(nd);
                if (!data.IsFixed())
                    reg_trans(data.GetVariable());
            }
        }
    }

    const Eigen::Matrix3d S_om = Skew3(omega);
    const Eigen::Vector3d ov(omega.x(), omega.y(), omega.z());
    const Eigen::Matrix3d P_perp = ov.squaredNorm() * Eigen::Matrix3d::Identity() - ov * ov.transpose();

    // Group 3x3 translational mass blocks M(oi, oj).
    std::map<std::pair<int, int>, Eigen::Matrix3d> m_blocks;
    for (int k = 0; k < M.outerSize(); ++k) {
        for (ChSparseMatrix::InnerIterator it(M, k); it; ++it) {
            const int r = (int)it.row(), c = (int)it.col();
            if (r < 0 || r >= n || c < 0 || c >= n)
                continue;
            const int orow = trans_base[(size_t)r];
            const int ocol = trans_base[(size_t)c];
            if (orow < 0 || ocol < 0)
                continue;
            auto& blk = m_blocks.emplace(std::make_pair(orow, ocol), Eigen::Matrix3d::Zero()).first->second;
            blk(r - orow, c - ocol) += it.value();
        }
    }

    std::vector<Eigen::Triplet<double>> tg, tk;
    auto emit3 = [&](int r0, int c0, const Eigen::Matrix3d& G3, const Eigen::Matrix3d& K3) {
        if (G_dense)
            G_dense->block<3, 3>(r0, c0) += G3;
        if (Kspin_dense)
            Kspin_dense->block<3, 3>(r0, c0) += K3;
        if (G_sparse || Kspin_sparse) {
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    if (G_sparse && G3(a, b) != 0.0)
                        tg.emplace_back(r0 + a, c0 + b, G3(a, b));
                    if (Kspin_sparse && K3(a, b) != 0.0)
                        tk.emplace_back(r0 + a, c0 + b, K3(a, b));
                }
        }
    };

    for (const auto& kv : m_blocks) {
        const Eigen::Matrix3d G3 = 2.0 * kv.second * S_om;
        const Eigen::Matrix3d K3 = -kv.second * P_perp;
        emit3(kv.first.first, kv.first.second, G3, K3);
    }

    for (const auto& rb : rot_blocks) {
        Eigen::Matrix3d I_loc;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                I_loc(a, b) = M.coeff(rb.off + a, rb.off + b);
        if (I_loc.norm() <= 0.0)
            continue;
        const ChVector3d ol_c = rb.Rmat.transpose() * omega;
        const Eigen::Vector3d ol(ol_c.x(), ol_c.y(), ol_c.z());
        const Eigen::Matrix3d Sol = Skew3(ol_c);
        const Eigen::Vector3d Iol = I_loc * ol;
        const Eigen::Matrix3d SIol = Skew3(ChVector3d(Iol.x(), Iol.y(), Iol.z()));
        const Eigen::Matrix3d G3 = I_loc * Sol + Sol * I_loc - SIol;
        const Eigen::Matrix3d K3 = (Sol * I_loc - SIol) * Sol;
        emit3(rb.off, rb.off, G3, K3);
    }

    if (G_sparse) {
        G_sparse->resize(n, n);
        G_sparse->setFromTriplets(tg.begin(), tg.end());
        G_sparse->makeCompressed();
    }
    if (Kspin_sparse) {
        Kspin_sparse->resize(n, n);
        Kspin_sparse->setFromTriplets(tk.begin(), tk.end());
        Kspin_sparse->makeCompressed();
    }
}

// Dense solution: the constraints are removed first, by restricting x to the null space of Cq, so
// that exactly the modes the model has are returned.
static void DenseModes(OmpSys* s, ChAssembly& assembly, int nmodes, bool damped, const ChVector3d& spin,
                       ChMatrixDynamic<std::complex<double>>& eigvects,
                       ChVectorDynamic<double>& freq, ChVectorDynamic<double>& zeta) {
    ModalDescriptor d(assembly);
    const int n = d.n;
    const bool has_spin = spin.Length2() > 0.0;
    const bool complex_modes = damped || has_spin;
    auto krm = [&](double kf, double rf, double mf, ChSparseMatrix* raw_out = nullptr) {
        assembly.LoadKRMMatrices(kf, rf, mf);
        d.desc.SetMassFactor(mf);
        ChSparsityPatternLearner spl(n, n);
        d.desc.PasteMassKRMMatrixInto(spl);
        ChSparseMatrix S(n, n);
        spl.Apply(S);
        S.setZeroValues();
        d.desc.PasteMassKRMMatrixInto(S);
        if (raw_out)
            *raw_out = S;
        return Eigen::MatrixXd(S);
    };
    ChSparseMatrix M_sp;
    Eigen::MatrixXd K = krm(1, 0, 0), M = krm(0, 0, 1, has_spin ? &M_sp : nullptr);
    Eigen::MatrixXd R = damped ? krm(0, 1, 0) : Eigen::MatrixXd::Zero(n, n);
    if (has_spin) {
        Eigen::MatrixXd G_spin, K_spin;
        BuildSpinMatrices(s, M_sp, spin, &G_spin, &K_spin, nullptr, nullptr);
        R += G_spin;
        K += K_spin;
    }
    // basis Z of the motions the constraints allow (row-equilibrated so mixed translation/rotation/penalty
    // constraints do not bias the rank threshold)
    Eigen::MatrixXd Z = Eigen::MatrixXd::Identity(n, n);
    if (d.m > 0 && n > 0) {
        Eigen::MatrixXd Cq(d.Jacobian());
        for (int i = 0; i < Cq.rows(); i++) {
            const double rn = Cq.row(i).norm();
            if (rn > 0.0)
                Cq.row(i) /= rn;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Cq.transpose());
        qr.setThreshold(1e-10);
        Eigen::MatrixXd Q = qr.householderQ();
        Z = Q.rightCols(n - qr.rank());
    }

    std::vector<ModeShape> modes;
    const int r = (int)Z.cols();
    if (r > 0) {
        Eigen::MatrixXd Kr = Z.transpose() * K * Z, Rr = Z.transpose() * R * Z, Mr = Z.transpose() * M * Z;
        // Symmetrically equilibrate Kr before SVD so stiff axial/penalty DOFs cannot hide softer flexible
        // modes in the rank threshold: Kr_hat = D * Kr * D = F_hat * G_hat => Kr = (D^-1 F_hat)(G_hat D^-1).
        Eigen::VectorXd dk(r);
        for (int i = 0; i < r; i++) {
            const double a = std::abs(Kr(i, i));
            dk(i) = (a > 1e-30 && std::isfinite(a)) ? (1.0 / std::sqrt(a)) : 1.0;
        }
        Eigen::MatrixXd Kr_hat = dk.asDiagonal() * Kr * dk.asDiagonal();
        // Kr = F G (rank k): with e = G q as position states, a motion without stiffness adds no
        // defective double zero eigenvalue
        Eigen::BDCSVD<Eigen::MatrixXd> svd(Kr_hat, Eigen::ComputeFullU | Eigen::ComputeFullV);
        svd.setThreshold(1e-12);
        const int k = (svd.singularValues().size() > 0 && svd.singularValues()(0) > 0) ? (int)svd.rank() : 0;
        Eigen::VectorXd root = svd.singularValues().head(k).cwiseSqrt();
        Eigen::MatrixXd dk_inv = dk.cwiseInverse().asDiagonal();
        Eigen::MatrixXd F = dk_inv * svd.matrixU().leftCols(k) * root.asDiagonal();
        Eigen::MatrixXd G = root.asDiagonal() * svd.matrixV().leftCols(k).transpose() * dk_inv;
        // rigid-body modes (0 Hz): the null space of Kr (mapped back through D)
        for (int i = k; i < r; i++)
            modes.push_back({0.0, (Z * dk.cwiseProduct(svd.matrixV().col(i))).cast<std::complex<double>>()});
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
        // Anchor zero-root cutoff to the median diagonal structural frequency (immune to stiff axial /
        // penalty roots at the top of the spectrum that would otherwise discard real flexible modes).
        std::vector<double> w_diag;
        w_diag.reserve(r);
        for (int i = 0; i < r; i++) {
            const double m_ii = Mr(i, i), k_ii = std::abs(Kr(i, i));
            if (m_ii > 1e-24 && k_ii > 0.0 && std::isfinite(m_ii) && std::isfinite(k_ii))
                w_diag.push_back(std::sqrt(k_ii / m_ii));
        }
        double omega_ref = 0.0;
        if (!w_diag.empty()) {
            std::nth_element(w_diag.begin(), w_diag.begin() + w_diag.size() / 2, w_diag.end());
            omega_ref = w_diag[w_diag.size() / 2];
        } else {
            const double m_tr = Mr.trace();
            if (m_tr > 1e-24)
                omega_ref = std::sqrt(std::abs(Kr.trace()) / m_tr);
        }
        const double zero = std::max(1e-6, 1e-5 * std::max(1.0, omega_ref));
        int rigid = r - k;  // zero roots left over: the velocities of undamped rigid-body modes
        for (auto& e : roots) {
            const std::complex<double> w = e.first;
            if (rigid > 0 && std::abs(w) <= zero) {
                rigid--;
                continue;
            }
            if (RepeatedRoot(w, complex_modes))
                continue;
            Eigen::VectorXcd v = V.col(e.second).tail(r);
            modes.push_back({w, Z.cast<std::complex<double>>() * (v / w)});
        }
    }
    StoreModes(modes, n, nmodes, complex_modes, eigvects, freq, zeta);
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
static void IterativeDampedModes(OmpSys* s, ChAssembly& assembly, int nmodes, int free, bool verbose,
                                 const ChVector3d& spin,
                                 ChMatrixDynamic<std::complex<double>>& eigvects, ChVectorDynamic<double>& freq,
                                 ChVectorDynamic<double>& zeta) {
    ModalDescriptor d(assembly);
    const int n = d.n, size = 2 * d.n + d.m;
    const bool has_spin = spin.Length2() > 0.0;
    ChSparseMatrix G_spin, K_spin;
    if (has_spin) {
        assembly.LoadKRMMatrices(0.0, 0.0, 1.0);
        d.desc.SetMassFactor(1.0);
        ChSparsityPatternLearner M_spl(n, n);
        d.desc.PasteMassKRMMatrixInto(M_spl);
        ChSparseMatrix M_sp(n, n);
        M_spl.Apply(M_sp);
        M_sp.setZeroValues();
        d.desc.PasteMassKRMMatrixInto(M_sp);
        BuildSpinMatrices(s, M_sp, spin, nullptr, nullptr, &G_spin, &K_spin);
    }
    ChSparseMatrix A(size, size), B(size, size);
    // A = [0 I 0; -(K+K_spin) -(R+G_spin) -Cq'; -Cq 0 0],  B = [I 0 0; 0 M 0; 0 0 0]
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
        if (has_spin) {
            for (int k = 0; k < K_spin.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(K_spin, k); it; ++it)
                    As.SetElement(n + it.row(), it.col(), -it.value(), false);
            for (int k = 0; k < G_spin.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(G_spin, k); it; ++it)
                    As.SetElement(n + it.row(), n + it.col(), -it.value(), false);
        }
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

// Assemble A = [-K, Cq'; Cq, 0] (with Cq signs flipped by the caller during scaling) and B = [M, 0; 0, 0].
static void BuildUndampedEigenProblemMatrices(ChAssembly& assembly,
                                              ChSystemDescriptor& temp_descriptor,
                                              ChSparseMatrix& A,
                                              ChSparseMatrix& B,
                                              int n_vars) {
    assembly.LoadKRMMatrices(-1.0, 0.0, 0.0);
    temp_descriptor.SetMassFactor(0.0);
    temp_descriptor.PasteMassKRMMatrixInto(A, 0, 0);

    assembly.LoadKRMMatrices(0.0, 0.0, 1.0);
    temp_descriptor.SetMassFactor(1.0);
    temp_descriptor.PasteMassKRMMatrixInto(B, 0, 0);

    assembly.LoadConstraintJacobians();
    temp_descriptor.PasteConstraintsJacobianMatrixInto(A, n_vars, 0);
    temp_descriptor.PasteConstraintsJacobianMatrixTransposedInto(A, 0, n_vars);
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

int omp_modal_set_spin(OmpSys* s, const double omega[3]) {
    OMP_TRY
    if (!s)
        return -1;
    s->modal_spin = omega ? V(omega) : ChVector3d(0.0, 0.0, 0.0);
    return 0;
    OMP_CATCH(-1)
}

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
    const bool has_spin = s->modal_spin.Length2() > 0.0;
    const bool complex_solve = (damped != 0) || has_spin;
    int free = 0;
    if (UseDenseModes(assembly, nmodes, complex_solve, free)) {
        DenseModes(s, assembly, nmodes, damped != 0, s->modal_spin, s->eigvects, f, zeta);
    } else if (complex_solve) {
        IterativeDampedModes(s, assembly, nmodes, free, verbose, s->modal_spin, s->eigvects, f, zeta);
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

// Collect bodies rigidly locked to ground (directly fixed, chained through ChLinkMateFix /
// ChLinkLockLock / 3-axis translating ChLinkMateGeneric links, or having zero translational
// norm in the constraint nullspace Z for dense-sized models).
static std::set<const ChBodyFrame*> GroundedBodies(OmpSys* s,
                                                   const std::shared_ptr<ChSystemDescriptor>& desc,
                                                   int nv) {
    std::set<const ChBodyFrame*> grounded;
    if (s->ground)
        grounded.insert(s->ground.get());
    for (auto& b : s->bodies)
        if (b && b->IsFixed())
            grounded.insert(b.get());

    auto locks_translation = [](const std::shared_ptr<ChLinkBase>& lk) -> bool {
        if (!lk || !lk->IsActive())
            return false;
        if (std::dynamic_pointer_cast<ChLinkMateFix>(lk))
            return true;
        if (auto mg = std::dynamic_pointer_cast<ChLinkMateGeneric>(lk))
            return mg->IsConstrainedX() && mg->IsConstrainedY() && mg->IsConstrainedZ();
        if (auto ll = std::dynamic_pointer_cast<ChLinkLockLock>(lk)) {
            if (auto* mk = dynamic_cast<ChLinkMaskLF*>(&ll->GetMask()))
                return mk->Constr_X().IsActive() && mk->Constr_Y().IsActive() && mk->Constr_Z().IsActive();
        }
        return false;
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& lk_base : s->sys.GetLinks()) {
            if (!locks_translation(lk_base))
                continue;
            auto lk = std::dynamic_pointer_cast<ChLink>(lk_base);
            if (!lk)
                continue;
            const ChBodyFrame* b1 = lk->GetBody1();
            const ChBodyFrame* b2 = lk->GetBody2();
            if (!b1 || !b2)
                continue;
            const bool g1 = grounded.count(b1) != 0;
            const bool g2 = grounded.count(b2) != 0;
            if (g1 && !g2) {
                grounded.insert(b2);
                changed = true;
            } else if (g2 && !g1) {
                grounded.insert(b1);
                changed = true;
            }
        }
    }

    const int m = desc ? (int)desc->CountActiveConstraints() : 0;
    if (desc && m > 0 && nv > 0 && nv <= 1200) {
        s->sys.LoadConstraintJacobians();
        ChSparsityPatternLearner spl_c(m, nv);
        desc->PasteConstraintsJacobianMatrixInto(spl_c);
        ChSparseMatrix Cq_s(m, nv);
        spl_c.Apply(Cq_s);
        Cq_s.setZeroValues();
        desc->PasteConstraintsJacobianMatrixInto(Cq_s);
        Eigen::MatrixXd Cq(Cq_s);
        for (int i = 0; i < m; ++i) {
            const double rn = Cq.row(i).norm();
            if (rn > 0.0)
                Cq.row(i) /= rn;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Cq.transpose());
        qr.setThreshold(1e-10);
        const int rank = (int)qr.rank();
        if (rank < nv) {
            const Eigen::MatrixXd Q = qr.householderQ();
            const Eigen::MatrixXd Z = Q.rightCols(nv - rank);
            for (auto& b : s->bodies) {
                if (!b || grounded.count(b.get()) || !b->Variables().IsActive())
                    continue;
                const int o = (int)b->Variables().GetOffset();
                if (o >= 0 && o + 3 <= nv && Z.middleRows(o, 3).norm() < 1e-8)
                    grounded.insert(b.get());
            }
        } else {
            for (auto& b : s->bodies)
                if (b)
                    grounded.insert(b.get());
        }
    }
    return grounded;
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
        const auto grounded = GroundedBodies(s, desc, nv);
        for (auto& b : s->bodies)
            if (b && !b->IsFixed() && !grounded.count(b.get()))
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

// Total free translating mass [kg], total rotational inertia about the system COM [kg*m^2],
// signed 6-DOF modal participation factors Gamma_{k,j} = copysign(|phi^H M r_j| / sqrt(phi^H M phi), Re(phi^H M r_j))
// (j = 0..5: Tx, Ty, Tz, Rx, Ry, Rz; Gamma_{k,j}^2 equals the effective modal mass/inertia),
// and per-FE-part modal strain energy fractions U_{k,p} / U_k in [0, 1] after omp_modal_solve.
int omp_modal_mass_summary(OmpSys* s,
                           int max_modes,
                           int max_parts,
                           double* total_mass_out,
                           double* total_inertia_out,
                           double* signed_pf_out,
                           double* part_strain_energy_out) {
    if (total_mass_out)
        total_mass_out[0] = total_mass_out[1] = total_mass_out[2] = 0.0;
    if (total_inertia_out)
        total_inertia_out[0] = total_inertia_out[1] = total_inertia_out[2] = 0.0;
    if (!s || s->eigvects.cols() == 0 || max_modes <= 0)
        return 0;
    try {
        std::set<ChNodeFEAbase*> internal;
        for (auto& mm : s->modal)
            if (mm.internal)
                for (auto& n : mm.internal->GetNodes())
                    internal.insert(n.get());
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        const int nv = (int)assembly.GetNumCoordsVelLevel();
        s->sys.DescriptorPrepareInject();
        auto desc = s->sys.GetSystemDescriptor();
        const int nvar = (int)desc->CountActiveVariables();
        if (nvar != nv || s->eigvects.rows() < nv)
            return 0;

        // Global mass matrix M
        s->sys.LoadKRMMatrices(0, 0, 1);
        desc->SetMassFactor(1);
        ChSparsityPatternLearner spl_m(nvar, nvar);
        desc->PasteMassKRMMatrixInto(spl_m);
        ChSparseMatrix M(nvar, nvar);
        spl_m.Apply(M);
        M.setZeroValues();
        desc->PasteMassKRMMatrixInto(M);

        // Translational influence vectors (cols 0..2) and nodal position vectors for exact COM
        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nv, 6);
        Eigen::MatrixXd Xpos = Eigen::MatrixXd::Zero(nv, 3);
        auto mark_trans = [&](ChVariables& v, const ChVector3d& p) {
            if (!v.IsActive())
                return;
            const int o = (int)v.GetOffset();
            if (o >= 0 && o + 3 <= nv) {
                R(o + 0, 0) = 1.0;
                R(o + 1, 1) = 1.0;
                R(o + 2, 2) = 1.0;
                Xpos(o + 0, 0) = p.x();
                Xpos(o + 1, 1) = p.y();
                Xpos(o + 2, 2) = p.z();
            }
        };
        const auto grounded = GroundedBodies(s, desc, nv);
        for (auto& b : s->bodies)
            if (b && !b->IsFixed() && !grounded.count(b.get()))
                mark_trans(b->Variables(), b->GetPos());
        for (auto& nb : s->nodes) {
            if (!nb || nb->IsFixed() || internal.count(nb.get()))
                continue;
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
                mark_trans(nr->Variables(), nr->GetPos());
            else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb))
                mark_trans(nx->Variables(), nx->GetPos());
        }

        // System center of mass from M * R_trans
        Eigen::MatrixXd MR_tr = M * R.leftCols(3);
        ChVector3d com(0, 0, 0);
        for (int a = 0; a < 3; ++a) {
            const double mt = R.col(a).dot(MR_tr.col(a));
            if (total_mass_out)
                total_mass_out[a] = mt;
            if (mt > 1e-18)
                com[a] = Xpos.col(a).dot(MR_tr.col(a)) / mt;
        }

        // Rotational rigid-body influence vectors about system COM (cols 3..5: Rx, Ry, Rz).
        // Velocity coordinates are [v_abs(3), omega_local(3)] for bodies and ChNodeFEAxyzrot.
        const ChVector3d axes[3] = {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1)};
        auto mark_rot = [&](ChVariables& v, const ChVector3d& p, const ChMatrix33<>* Rmat) {
            if (!v.IsActive())
                return;
            const int o = (int)v.GetOffset();
            const int dof = (int)v.GetDOF();
            if (o < 0 || o + 3 > nv)
                return;
            const ChVector3d d = p - com;
            for (int a = 0; a < 3; ++a) {
                const ChVector3d vel = Vcross(axes[a], d);
                R(o + 0, 3 + a) = vel.x();
                R(o + 1, 3 + a) = vel.y();
                R(o + 2, 3 + a) = vel.z();
                if (Rmat && dof >= 6 && o + 6 <= nv) {
                    const ChVector3d wl = Rmat->transpose() * axes[a];
                    R(o + 3, 3 + a) = wl.x();
                    R(o + 4, 3 + a) = wl.y();
                    R(o + 5, 3 + a) = wl.z();
                }
            }
        };
        for (auto& b : s->bodies)
            if (b && !b->IsFixed() && !grounded.count(b.get())) {
                const ChMatrix33<> Rmat = b->GetRotMat();
                mark_rot(b->Variables(), b->GetPos(), &Rmat);
            }
        for (auto& nb : s->nodes) {
            if (!nb || nb->IsFixed() || internal.count(nb.get()))
                continue;
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
                const ChMatrix33<> Rmat = nr->GetRotMat();
                mark_rot(nr->Variables(), nr->GetPos(), &Rmat);
            } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
                mark_rot(nx->Variables(), nx->GetPos(), nullptr);
            }
        }

        Eigen::MatrixXd MR = M * R;
        if (total_inertia_out) {
            for (int a = 0; a < 3; ++a)
                total_inertia_out[a] = R.col(3 + a).dot(MR.col(3 + a));
        }

        const int nm = (int)std::min<Eigen::Index>(s->eigvects.cols(), max_modes);
        if (signed_pf_out) {
            for (int k = 0; k < nm; ++k) {
                const Eigen::VectorXcd phi = s->eigvects.col(k).head(nv);
                const Eigen::VectorXcd Mphi = M * phi;
                const double mk = std::abs(phi.dot(Mphi));
                const double inv_sqrt_mk = mk > 1e-30 ? (1.0 / std::sqrt(mk)) : 0.0;
                for (int j = 0; j < 6; ++j) {
                    const std::complex<double> lc = phi.dot(MR.col(j).cast<std::complex<double>>());
                    const double mag = std::abs(lc) * inv_sqrt_mk;
                    signed_pf_out[6 * k + j] = (mag > 0.0) ? std::copysign(mag, lc.real()) : 0.0;
                }
            }
        }

        // Per-FE-part modal strain energy fractions U_{k,p} / U_k in [0, 1]
        const int nparts = (part_strain_energy_out && max_parts > 0) ? std::min((int)s->parts.size(), max_parts) : 0;
        if (part_strain_energy_out && nparts > 0) {
            std::fill(part_strain_energy_out, part_strain_energy_out + (size_t)nm * (size_t)nparts, 0.0);
            std::set<const ChMesh*> reduced_meshes;
            for (auto& mm : s->modal)
                if (mm.reduced && mm.internal)
                    reduced_meshes.insert(mm.internal.get());
            s->sys.LoadKRMMatrices(1, 0, 0);
            desc->SetMassFactor(0);
            ChSparsityPatternLearner spl_k(nvar, nvar);
            desc->PasteMassKRMMatrixInto(spl_k);
            ChSparseMatrix K(nvar, nvar);
            spl_k.Apply(K);
            K.setZeroValues();
            desc->PasteMassKRMMatrixInto(K);

            std::vector<double> u_tot(nm, 0.0);
            for (int k = 0; k < nm; ++k) {
                const Eigen::VectorXcd phi = s->eigvects.col(k).head(nv);
                u_tot[k] = std::max(0.0, 0.5 * (phi.dot(K * phi)).real());
            }

            std::vector<double> u_part_sum(nm, 0.0);
            struct VarSlice {
                int loc;
                int glob;
                int dof;
            };
            std::vector<VarSlice> slices;
            for (int p = 0; p < nparts; ++p) {
                // Skip unreduced element stiffness blocks of Chrono::Modal reduced parts: their
                // internal nodes are replaced by modal coordinates in K and eigvects, so reading
                // stale element Ke blocks would corrupt u_part_sum and the denominator.
                if (reduced_meshes.count(s->parts[p].mesh.get()))
                    continue;
                std::vector<double> u_p(nm, 0.0);
                for (auto& el : s->parts[p].elems) {
                    auto eg = std::dynamic_pointer_cast<ChElementGeneric>(el);
                    if (!eg)
                        continue;
                    auto& kb = eg->Kstiffness();
                    const auto& Ke = kb.GetMatrix();
                    const int dim = (int)Ke.rows();
                    if (dim <= 0 || (int)Ke.cols() != dim)
                        continue;
                    slices.clear();
                    int loc = 0;
                    const size_t nv_el = kb.GetNumVariables();
                    for (size_t m = 0; m < nv_el; ++m) {
                        ChVariables* v = kb.GetVariable((unsigned int)m);
                        if (!v)
                            continue;
                        const int dof = (int)v->GetDOF();
                        if (v->IsActive()) {
                            const int glob = (int)v->GetOffset();
                            if (glob >= 0 && glob + dof <= nv && loc + dof <= dim)
                                slices.push_back({loc, glob, dof});
                        }
                        loc += dof;
                    }
                    if (slices.empty())
                        continue;
                    Eigen::VectorXcd phi_e(dim);
                    for (int k = 0; k < nm; ++k) {
                        phi_e.setZero();
                        for (const auto& sl : slices)
                            phi_e.segment(sl.loc, sl.dof) = s->eigvects.col(k).segment(sl.glob, sl.dof);
                        const double ue = 0.5 * (phi_e.dot(Ke * phi_e)).real();
                        if (ue > 0.0 && std::isfinite(ue))
                            u_p[k] += ue;
                    }
                }
                for (int k = 0; k < nm; ++k) {
                    part_strain_energy_out[k * nparts + p] = u_p[k];
                    u_part_sum[k] += u_p[k];
                }
            }
            for (int k = 0; k < nm; ++k) {
                const double denom = std::max(u_tot[k], u_part_sum[k]);
                for (int p = 0; p < nparts; ++p) {
                    part_strain_energy_out[k * nparts + p] =
                        (denom > 1e-18) ? std::min(1.0, part_strain_energy_out[k * nparts + p] / denom) : 0.0;
                }
            }
        }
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

namespace {

// Query available physical RAM for memory-budgeted frequency-response worker sizing.
// Used only as an anti-oversubscription performance tuning default (overridable via
// OMP_FREQ_MEM_BUDGET_MB).
uint64_t QueryAvailableRamBytes() {
#ifdef __APPLE__
    uint64_t total = 0;
    size_t len = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0)
        total = 0;
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0) {
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
            KERN_SUCCESS) {
            uint64_t pages =
                static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count) +
                static_cast<uint64_t>(vm.purgeable_count);
            uint64_t avail = pages * static_cast<uint64_t>(page_size);
            if (total > 0 && avail > total)
                avail = total;
            if (avail > 0)
                return avail;
        }
    }
    if (total > 0)
        return total / 2;
#elif defined(__linux__)
    std::ifstream in("/proc/meminfo");
    if (in) {
        std::string key;
        uint64_t val_kb = 0;
        std::string unit;
        uint64_t mem_avail = 0, mem_free = 0, buffers = 0, cached = 0;
        bool has_avail = false;
        while (in >> key >> val_kb) {
            std::getline(in, unit);
            if (key == "MemAvailable:") {
                mem_avail = val_kb;
                has_avail = true;
            } else if (key == "MemFree:") {
                mem_free = val_kb;
            } else if (key == "Buffers:") {
                buffers = val_kb;
            } else if (key == "Cached:") {
                cached = val_kb;
            }
        }
        uint64_t avail_kb = has_avail ? mem_avail : (mem_free + buffers + cached);
        if (avail_kb > 0)
            return avail_kb * 1024ULL;
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0)
        return static_cast<uint64_t>(st.ullAvailPhys);
#endif
    return 8ULL * 1024ULL * 1024ULL * 1024ULL;
}

// Query current process resident memory / physical footprint in bytes (0 if unavailable).
uint64_t QueryProcessFootprintBytes() {
#ifdef __APPLE__
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        if (vm_info.phys_footprint > 0)
            return static_cast<uint64_t>(vm_info.phys_footprint);
        return static_cast<uint64_t>(vm_info.resident_size);
    }
#elif defined(__linux__)
    std::ifstream in("/proc/self/statm");
    uint64_t size_pages = 0, res_pages = 0;
    if (in >> size_pages >> res_pages) {
        long page_size = sysconf(_SC_PAGESIZE);
        if (page_size > 0)
            return res_pages * static_cast<uint64_t>(page_size);
    }
#elif defined(_WIN32)
    struct OmpProcMemCounters {
        DWORD cb;
        DWORD PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    };
    using GetMemFn = BOOL(WINAPI*)(HANDLE, OmpProcMemCounters*, DWORD);
    if (HMODULE k32 = GetModuleHandleA("kernel32.dll")) {
        auto fn = reinterpret_cast<GetMemFn>(GetProcAddress(k32, "K32GetProcessMemoryInfo"));
        if (fn) {
            OmpProcMemCounters pmc{};
            pmc.cb = sizeof(pmc);
            if (fn(GetCurrentProcess(), &pmc, sizeof(pmc)))
                return static_cast<uint64_t>(pmc.WorkingSetSize);
        }
    }
#endif
    return 0ULL;
}

// Memory budget for concurrent frequency-response SparseLU workers.
// Defaults to half of available physical RAM; override with OMP_FREQ_MEM_BUDGET_MB for tuning/testing.
uint64_t FreqMemBudgetBytes(uint64_t avail_ram_bytes) {
    if (const char* env = std::getenv("OMP_FREQ_MEM_BUDGET_MB")) {
        char* end = nullptr;
        double mb = std::strtod(env, &end);
        if (end != env && std::isfinite(mb) && mb > 0.0) {
            double bytes = mb * 1024.0 * 1024.0;
            if (bytes >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
                return std::numeric_limits<uint64_t>::max();
            return std::max<uint64_t>(1024ULL * 1024ULL, static_cast<uint64_t>(bytes));
        }
    }
    return std::max<uint64_t>(256ULL * 1024ULL * 1024ULL, avail_ram_bytes / 2ULL);
}

// Returns true when compressed ColMajor matrix A has a symmetric sparsity pattern:
// every off-diagonal entry (r, c) has a matching transpose entry (c, r).
bool HasSymmetricPattern(const Eigen::SparseMatrix<std::complex<double>, Eigen::ColMajor>& A) {
    const int n = static_cast<int>(A.cols());
    if (A.rows() != n)
        return false;
    const int* outer = A.outerIndexPtr();
    const int* inner = A.innerIndexPtr();
    for (int c = 0; c < n; ++c) {
        const int begin = outer[c];
        const int end = outer[c + 1];
        for (int p = begin; p < end; ++p) {
            const int r = inner[p];
            if (r == c)
                continue;
            const int* r_begin = inner + outer[r];
            const int* r_end = inner + outer[r + 1];
            if (!std::binary_search(r_begin, r_end, c))
                return false;
        }
    }
    return true;
}

}  // namespace

struct OmpFreqJob {
    using C = std::complex<double>;
    using SpC = Eigen::SparseMatrix<C, Eigen::ColMajor>;
    int n = 0, m = 0;
    double eta = 0, kscale = 1;
    // Canonical compressed CSC template holding K + i*eta*K + kscale*(C + C^T) with explicit zeros
    // at every (r, c) of M, Rd, and the diagonal so every frequency shares the exact same pattern.
    SpC base_mat;
    std::vector<double> val_m, val_r;
    bool sym_pattern = false;
    bool use_amd = false;
    std::vector<double> freqs, omega;
    Eigen::VectorXcd rhs;
    // Per-frequency completion flags so all SparseLU worker buffers and linearized matrices
    // are released immediately after the final chunk completes (independent of chunk ordering).
    std::vector<uint8_t> solved;
    int remaining = 0;
    // Memory-budgeted worker cap measured from the first single-threaded probe factorization.
    bool probed = false;
    int worker_mem_cap = 0;
    uint64_t bytes_per_worker = 0;
    // Per-worker SparseLU instances persisted across omp_freq_solve chunks so symbolic analysis
    // runs once per worker. Uses AMDOrdering on symmetric sparsity patterns (much lower fill-in on
    // 3D FE meshes than COLAMD's A^T A ordering) and falls back to COLAMDOrdering when unsymmetric.
    // Note: Z(w) = K - w^2 M + i(w R + eta K) is complex symmetric non-Hermitian (Z^T = Z != Z^H),
    // so general SparseLU with partial pivoting is used rather than Hermitian SimplicialLDLT (L D L^H).
    struct WorkerLU {
        using LuAmd = Eigen::SparseLU<SpC, Eigen::AMDOrdering<int>>;
        using LuColamd = Eigen::SparseLU<SpC, Eigen::COLAMDOrdering<int>>;
        std::unique_ptr<LuAmd> lu_amd;
        std::unique_ptr<LuColamd> lu_colamd;
        bool use_amd = false;
        bool analyzed = false;

        explicit WorkerLU(bool amd) : use_amd(amd) {
            if (amd)
                lu_amd = std::make_unique<LuAmd>();
            else
                lu_colamd = std::make_unique<LuColamd>();
        }
        Eigen::ComputationInfo factorize(const SpC& A) {
            if (use_amd) {
                if (!analyzed) {
                    lu_amd->analyzePattern(A);
                    analyzed = true;
                }
                lu_amd->factorize(A);
                return lu_amd->info();
            } else {
                if (!analyzed) {
                    lu_colamd->analyzePattern(A);
                    analyzed = true;
                }
                lu_colamd->factorize(A);
                return lu_colamd->info();
            }
        }
        Eigen::VectorXcd solve(const Eigen::VectorXcd& b) const {
            if (use_amd)
                return lu_amd->solve(b);
            return lu_colamd->solve(b);
        }
        Eigen::Index nnzFactors() const {
            return use_amd ? (lu_amd->nnzL() + lu_amd->nnzU()) : (lu_colamd->nnzL() + lu_colamd->nnzU());
        }
    };
    std::vector<std::unique_ptr<WorkerLU>> workers;
    SpC kkt(double w) const {
        SpC A = base_mat;
        C* vals = A.valuePtr();
        const double w2 = w * w;
        const Eigen::Index nnz = A.nonZeros();
        for (Eigen::Index p = 0; p < nnz; ++p) {
            const double mv = val_m[(size_t)p];
            const double rv = val_r[(size_t)p];
            if (mv != 0.0 || rv != 0.0)
                vals[p] += C(-w2 * mv, w * rv);
        }
        return A;
    }
};

extern "C" {

int omp_freq_prepare(OmpSys* s, const double* freqs, int nf, double eta) {
    OMP_TRY
    s->freq_job.reset();
    if (nf <= 0 || !freqs)
        throw std::runtime_error("frequency response requires at least one frequency");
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
    {
        using C = OmpFreqJob::C;
        std::vector<Eigen::Triplet<C>> t;
        t.reserve((size_t)K.nonZeros() + (size_t)M.nonZeros() + (size_t)Rd.nonZeros() +
                  2 * (size_t)Cq.nonZeros() + (size_t)(n + m));
        for (int k = 0; k < K.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(K, k); it; ++it)
                t.emplace_back((int)it.row(), (int)it.col(), C(it.value(), it.value() * eta));
        for (int k = 0; k < M.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(M, k); it; ++it)
                t.emplace_back((int)it.row(), (int)it.col(), C(0.0, 0.0));
        for (int k = 0; k < Rd.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(Rd, k); it; ++it)
                t.emplace_back((int)it.row(), (int)it.col(), C(0.0, 0.0));
        for (int k = 0; k < Cq.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(Cq, k); it; ++it) {
                const int r = n + (int)it.row(), c = (int)it.col();
                const C v(kscale * it.value(), 0.0);
                t.emplace_back(r, c, v);
                t.emplace_back(c, r, v);
            }
        // explicit zeros keep the pattern identical at every frequency (and give a diagonal entry)
        for (int i = 0; i < n + m; i++)
            t.emplace_back(i, i, C(0.0, 0.0));
        job->base_mat.resize(n + m, n + m);
        job->base_mat.setFromTriplets(t.begin(), t.end());
        job->base_mat.makeCompressed();
    }
    {
        const Eigen::Index nnz = job->base_mat.nonZeros();
        job->val_m.assign((size_t)nnz, 0.0);
        job->val_r.assign((size_t)nnz, 0.0);
        const int* outer = job->base_mat.outerIndexPtr();
        const int* inner = job->base_mat.innerIndexPtr();
        auto scatter = [&](const ChSparseMatrix& src, std::vector<double>& dst) {
            for (int k = 0; k < src.outerSize(); ++k) {
                for (ChSparseMatrix::InnerIterator it(src, k); it; ++it) {
                    const int r = (int)it.row(), c = (int)it.col();
                    const int* begin = inner + outer[c];
                    const int* end = inner + outer[c + 1];
                    const int* pos = std::lower_bound(begin, end, r);
                    if (pos != end && *pos == r)
                        dst[(size_t)(pos - inner)] += it.value();
                }
            }
        };
        scatter(M, job->val_m);
        scatter(Rd, job->val_r);
    }
    job->sym_pattern = HasSymmetricPattern(job->base_mat);
    // Eigen::SparseLU works best with COLAMDOrdering by default (AMDOrdering can degrade severely on
    // 3D Tet4 meshes inside Eigen's supernodal LU); allow explicit opt-in via OMP_FREQ_ORDERING=amd.
    job->use_amd = false;
    if (const char* ord_env = std::getenv("OMP_FREQ_ORDERING")) {
        if (std::strcmp(ord_env, "amd") == 0 || std::strcmp(ord_env, "AMD") == 0)
            job->use_amd = true;
        else if (std::strcmp(ord_env, "colamd") == 0 || std::strcmp(ord_env, "COLAMD") == 0)
            job->use_amd = false;
    }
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
    job->solved.assign((size_t)nf, 0);
    job->remaining = nf;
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
    const int max_threads = std::max(1, s->threads);
    int unsolved_in_chunk = 0;
    for (int k = k0; k < k1; k++)
        if (!job->solved[(size_t)k])
            unsolved_in_chunk++;
    const bool is_final_chunk = (unsolved_in_chunk == job->remaining);

    auto singular_msg = [&](int k) {
        return "the linearized system is singular at " + std::to_string(job->freqs[k]) +
               " Hz (a motion that no support, spring, mass or damping resists, e.g. a "
               "free rigid-body motion at 0 Hz)";
    };

    // On the first frequency of a sweep, factorize one frequency single-threaded first so we
    // measure the actual SparseLU factor footprint (nnzL + nnzU + Eigen memInit floor + process
    // RSS delta) and size concurrent workers to fit comfortably within the host memory budget
    // (half of available RAM by default, or OMP_FREQ_MEM_BUDGET_MB).
    int par_k0 = k0;
    if (!job->probed) {
        if (s->Cancelled()) {
            s->freq_job.reset();
            job.reset();
            throw std::runtime_error("stopped by user");
        }
        const uint64_t avail_before = QueryAvailableRamBytes();
        const uint64_t rss_before = QueryProcessFootprintBytes();
        if (job->workers.empty())
            job->workers.push_back(std::make_unique<OmpFreqJob::WorkerLU>(job->use_amd));
        auto& w0 = *job->workers[0];
        SpC A0 = job->kkt(job->omega[k0]);
        const Eigen::Index dim = A0.rows();
        const Eigen::Index annz = A0.nonZeros();
        if (w0.factorize(A0) != Eigen::Success) {
            s->freq_job.reset();
            job.reset();
            throw std::runtime_error(singular_msg(k0));
        }
        Eigen::VectorXcd x0 = w0.solve(job->rhs);
        for (int i = 0; i < n; i++)
            s->eigvects(i, k0) = x0(i);
        const uint64_t rss_after = QueryProcessFootprintBytes();
        const uint64_t rss_delta = (rss_after > rss_before) ? (rss_after - rss_before) : 0ULL;
        const uint64_t nnz_lu = static_cast<uint64_t>(std::max<Eigen::Index>(0, w0.nnzFactors()));
        const uint64_t factor_bytes = nnz_lu * static_cast<uint64_t>(sizeof(OmpFreqJob::C) + sizeof(int));
        // Eigen::SparseLU::memInit pre-allocates fillfactor(=20)*annz for lusup, ucol, usub and
        // 5*annz for lsub, plus input matrix copy and panel workspaces.
        const uint64_t init_floor_bytes =
            static_cast<uint64_t>(annz) * static_cast<uint64_t>(40 * sizeof(OmpFreqJob::C) + 25 * sizeof(int)) +
            static_cast<uint64_t>(dim) * static_cast<uint64_t>(32 * sizeof(OmpFreqJob::C) + 48 * sizeof(int));
        const uint64_t raw_worker = std::max({factor_bytes, init_floor_bytes, rss_delta, static_cast<uint64_t>(1024)});
        // 1.5x safety multiplier accounts for 1.5x geometric expansion copies inside SparseLU::expand()
        // and transient panel workspace across concurrent workers.
        job->bytes_per_worker = static_cast<uint64_t>(static_cast<double>(raw_worker) * 1.5);
        const uint64_t budget_bytes = FreqMemBudgetBytes(avail_before);
        const uint64_t allowed =
            std::max<uint64_t>(1ULL, budget_bytes / std::max<uint64_t>(1ULL, job->bytes_per_worker));
        job->worker_mem_cap = static_cast<int>(
            std::min<uint64_t>(static_cast<uint64_t>(std::numeric_limits<int>::max()), allowed));
        job->probed = true;
        par_k0 = k0 + 1;
        if (std::getenv("OMP_FREQ_VERBOSE") != nullptr) {
            std::fprintf(
                stderr,
                "omp_freq_solve: ordering=%s (sym=%d) dim=%lld annz=%lld nnzLU=%llu "
                "raw=%.1f MB est/worker=%.1f MB budget=%.1f MB avail=%.1f MB -> cap=%d (req=%d)\n",
                job->use_amd ? "AMD" : "COLAMD", job->sym_pattern ? 1 : 0, (long long)dim, (long long)annz,
                (unsigned long long)nnz_lu, (double)raw_worker / (1024.0 * 1024.0),
                (double)job->bytes_per_worker / (1024.0 * 1024.0), (double)budget_bytes / (1024.0 * 1024.0),
                (double)avail_before / (1024.0 * 1024.0), std::min(max_threads, job->worker_mem_cap), max_threads);
        }
    }

    const int par_cnt = k1 - par_k0;
    if (par_cnt > 0) {
        // frequencies are independent: solve them in parallel within both this system's thread
        // budget and the measured memory-budgeted worker cap, each worker reusing its SparseLU
        // symbolic factorization across frequencies and across chunks
        const int mem_cap = job->worker_mem_cap > 0 ? job->worker_mem_cap : max_threads;
        const int nthreads = std::max(1, std::min<int>(par_cnt, std::min(max_threads, mem_cap)));
        // If this chunk covers all remaining unsolved frequencies and needs fewer workers than
        // prior chunks, release the surplus SparseLU factorizations before starting the final chunk.
        if (is_final_chunk && (int)job->workers.size() > nthreads) {
            job->workers.resize((size_t)nthreads);
            job->workers.shrink_to_fit();
        }
        while ((int)job->workers.size() < nthreads)
            job->workers.push_back(std::make_unique<OmpFreqJob::WorkerLU>(job->use_amd));
        std::vector<std::string> errors((size_t)nthreads);
        auto run_worker = [&](int th) {
            try {
                auto& w = *job->workers[(size_t)th];
                for (int k = par_k0 + th; k < k1; k += nthreads) {
                    if (s->Cancelled())
                        break;
                    SpC A = job->kkt(job->omega[k]);
                    if (w.factorize(A) != Eigen::Success)
                        throw std::runtime_error(singular_msg(k));
                    Eigen::VectorXcd x = w.solve(job->rhs);
                    for (int i = 0; i < n; i++)
                        s->eigvects(i, k) = x(i);
                }
            } catch (const std::exception& e) {
                errors[(size_t)th] = e.what();
            } catch (...) {
                errors[(size_t)th] = "unknown error in omp_freq_solve";
            }
            // On the final chunk, release this worker's SparseLU factor immediately when its
            // frequencies finish instead of holding it while waiting for sibling threads to join.
            if (is_final_chunk)
                job->workers[(size_t)th].reset();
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
        if (s->Cancelled()) {
            s->freq_job.reset();
            job.reset();
            throw std::runtime_error("stopped by user");
        }
        for (auto& e : errors)
            if (!e.empty()) {
                s->freq_job.reset();
                job.reset();
                throw std::runtime_error(e);
            }
    }
    for (int k = k0; k < k1; k++) {
        if (!job->solved[(size_t)k]) {
            job->solved[(size_t)k] = 1;
            job->remaining--;
        }
    }
    if (job->remaining <= 0) {
        // Every frequency in the sweep has been solved: release all per-worker SparseLU
        // factorizations and linearized matrix buffers immediately so subsequent coupled
        // stages (e.g. acoustic WBM) do not inherit resident LU memory. Solved complex
        // displacements remain in s->eigvects (with s->resp_omega and s->x0) for
        // omp_freq_maxabs / omp_freq_show / ODS / WBM velocity extraction.
        s->freq_job.reset();
        job.reset();
    }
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
    if (!s)
        return;
    // Defensively drop any unfinished frequency-response solver state on restore; post-processing
    // queries (omp_freq_show / omp_freq_maxabs) read only s->eigvects, s->resp_omega and s->x0.
    s->freq_job.reset();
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
    // pre-buckling state: their difference is the stress stiffness of the reference loads. The reference stiffness and
    // the pre-buckling solve leave out the geometric stiffness of the multiphysics solids: at a reference state
    // prestressed by imposed temperatures (thermal eigenstress) it would otherwise be in K0 and cancel in K1 - K0, so
    // that the thermal stress would not count as load. At a stress-free reference state it is zero anyway.
    ChSparseMatrix K0, K1, Cq;
    bool ok;
    {
        MpMaterialStiffnessOnly material_stiffness(s);
        s->sys.GetStiffnessMatrix(K0);
        ok = s->sys.DoStaticLinear();
    }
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

int omp_buckling_solve_vlasov(OmpSys* s,
                              const double params[9],
                              const double offset_and_th[4],
                              int bc_kind,
                              int nelem,
                              double p_ref,
                              int nmodes,
                              double* load_factors) {
    try {
        if (!params || !load_factors || nmodes <= 0)
            throw std::runtime_error("invalid argument in omp_buckling_solve_vlasov");
        const double L = params[0];
        const double E = params[1];
        const double G = params[2];
        const double A = params[3];
        const double Iyy = params[4];
        const double Izz = params[5];
        const double J = params[6];
        const double Iw = params[7];
        const double ys = offset_and_th ? offset_and_th[0] : 0.0;
        const double zs = offset_and_th ? offset_and_th[1] : 0.0;
        const double alpha = offset_and_th ? offset_and_th[2] : 0.0;
        const double delta_t = offset_and_th ? offset_and_th[3] : 0.0;
        const double Ip = (params[8] > 0.0) ? params[8] : (Iyy + Izz + A * (ys * ys + zs * zs));

        if (!(L > 0.0) || !(E > 0.0) || !(A > 0.0) || !(Iyy > 0.0) || !(Izz > 0.0) || !(Ip > 0.0))
            throw std::runtime_error("Vlasov buckling: L, E, A, Iyy, Izz, and Ip must be positive");
        if (G < 0.0 || J < 0.0 || Iw < 0.0)
            throw std::runtime_error("Vlasov buckling: G, J, and Iw must be non-negative");

        const int nel = std::max(4, std::min(128, nelem > 0 ? nelem : 16));
        const double le = L / (double)nel;
        const int ndof_total = 6 * (nel + 1);

        // Cubic Hermite bending stiffness (4x4) and gradient matrix int N' N'^T dx (4x4).
        const double le2 = le * le;
        const double le3 = le2 * le;
        Eigen::Matrix4d Kb_unit, Hg;
        Kb_unit << 12.0, 6.0 * le, -12.0, 6.0 * le,
            6.0 * le, 4.0 * le2, -6.0 * le, 2.0 * le2,
            -12.0, -6.0 * le, 12.0, -6.0 * le,
            6.0 * le, 2.0 * le2, -6.0 * le, 4.0 * le2;
        Kb_unit /= le3;
        Hg << 36.0, 3.0 * le, -36.0, 3.0 * le,
            3.0 * le, 4.0 * le2, -3.0 * le, -le2,
            -36.0, -3.0 * le, 36.0, -3.0 * le,
            3.0 * le, -le2, -3.0 * le, 4.0 * le2;
        Hg /= (30.0 * le);

        Eigen::MatrixXd K0 = Eigen::MatrixXd::Zero(ndof_total, ndof_total);
        Eigen::MatrixXd Bg = Eigen::MatrixXd::Zero(ndof_total, ndof_total);  // B = -K_g (unit compression P = 1)
        const double r02 = Ip / A;

        for (int e = 0; e < nel; ++e) {
            const int n0 = 6 * e;
            const int n1 = 6 * (e + 1);
            const int dv[4] = {n0 + 0, n0 + 1, n1 + 0, n1 + 1};   // (v, v') bending about z (Izz)
            const int dw[4] = {n0 + 2, n0 + 3, n1 + 2, n1 + 3};   // (w, w') bending about y (Iyy)
            const int dp[4] = {n0 + 4, n0 + 5, n1 + 4, n1 + 5};   // (phi, phi') torsion + Vlasov warping (Iw)

            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    const double kb = Kb_unit(a, b);
                    const double hg = Hg(a, b);
                    K0(dv[a], dv[b]) += (E * Izz) * kb;
                    K0(dw[a], dw[b]) += (E * Iyy) * kb;
                    K0(dp[a], dp[b]) += (E * Iw) * kb + (G * J) * hg;

                    Bg(dv[a], dv[b]) += hg;
                    Bg(dw[a], dw[b]) += hg;
                    Bg(dp[a], dp[b]) += r02 * hg;
                    if (zs != 0.0) {
                        Bg(dv[a], dp[b]) += zs * hg;
                        Bg(dp[a], dv[b]) += zs * hg;
                    }
                    if (ys != 0.0) {
                        Bg(dw[a], dp[b]) += -ys * hg;
                        Bg(dp[a], dw[b]) += -ys * hg;
                    }
                }
            }
        }

        std::vector<char> fixed((size_t)ndof_total, 0);
        auto fix_end = [&](int node, bool slope_fixed) {
            const int o = 6 * node;
            fixed[(size_t)(o + 0)] = 1;
            fixed[(size_t)(o + 2)] = 1;
            fixed[(size_t)(o + 4)] = 1;
            if (slope_fixed) {
                fixed[(size_t)(o + 1)] = 1;
                fixed[(size_t)(o + 3)] = 1;
                fixed[(size_t)(o + 5)] = 1;
            }
        };
        if (bc_kind == 1) {
            fix_end(0, true);
            fix_end(nel, true);
        } else if (bc_kind == 2) {
            fix_end(0, true);
        } else if (bc_kind == 3) {
            fix_end(0, false);
            fix_end(nel, true);
        } else {
            fix_end(0, false);
            fix_end(nel, false);
        }

        std::vector<int> free_idx;
        free_idx.reserve((size_t)ndof_total);
        for (int i = 0; i < ndof_total; ++i)
            if (!fixed[(size_t)i])
                free_idx.push_back(i);
        const int nf = (int)free_idx.size();
        if (nf <= 0)
            return 0;

        Eigen::MatrixXd Kr(nf, nf), Br(nf, nf);
        for (int a = 0; a < nf; ++a) {
            for (int b = 0; b < nf; ++b) {
                Kr(a, b) = K0(free_idx[(size_t)a], free_idx[(size_t)b]);
                Br(a, b) = Bg(free_idx[(size_t)a], free_idx[(size_t)b]);
            }
        }
        // Symmetrize cleanly against rounding before generalized symmetric solve.
        Kr = 0.5 * (Kr + Kr.transpose()).eval();
        Br = 0.5 * (Br + Br.transpose()).eval();

        // K0 q = P * Bg q  <=>  Br is SPD (when r02 > ys^2 + zs^2) -> GeneralizedSelfAdjointEigenSolver(Kr, Br).
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(Kr, Br, Eigen::EigenvaluesOnly);
        if (es.info() != Eigen::Success)
            throw std::runtime_error("Vlasov buckling generalized eigensolve failed");

        const double p_th = E * A * alpha * delta_t;
        const double p_scale = (p_ref != 0.0) ? p_ref : ((p_th != 0.0) ? p_th : 1.0);

        std::vector<double> vals;
        vals.reserve((size_t)es.eigenvalues().size());
        for (Eigen::Index i = 0; i < es.eigenvalues().size(); ++i) {
            const double lam = es.eigenvalues()(i);
            if (std::isfinite(lam) && lam > 0.0)
                vals.push_back(lam / p_scale);
        }
        std::sort(vals.begin(), vals.end());
        const int found = (int)std::min<size_t>(vals.size(), (size_t)nmodes);
        for (int i = 0; i < found; ++i)
            load_factors[i] = vals[(size_t)i];
        return found;
    } catch (const std::exception& e) {
        omp_set_err(s, e.what());
        return -1;
    } catch (...) {
        omp_set_err(s, "unknown error in omp_buckling_solve_vlasov");
        return -1;
    }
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

