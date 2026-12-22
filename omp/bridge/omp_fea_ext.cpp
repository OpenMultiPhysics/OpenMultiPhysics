// =============================================================================
// omp_fea_ext — FE solid extensions of the omp_chrono bridge:
//   1. Materials of the multiphysics deformation parts (ChFEModelDeformation /
//      ChFEModelThermoDeformation): J2 elastoplasticity
//      (ChMaterial3DStressPlasticJ2, isotropic linear + Voce and kinematic
//      hardening), Mooney-Rivlin and Ogden hyperelasticity
//      (ChMaterial3DStressOgden); equivalent plastic strain read-out.
//   2. Distributing (RBE3) coupling of translational FE nodes to a body
//      (ChLinkNodeSetFrame) and rigid (RBE2) coupling of FE nodes to a body
//      (ChLinkNodeSetFrameRigid).
//   3. Bolt pretension section: two RBE3 references on the two faces of a cut,
//      a ChLinkMotorLinearForce that applies the preload, then a
//      ChLinkMotorLinearPosition that locks the reached length.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "chrono/fea/ChLinkNodeSetFrame.h"
#include "chrono/fea/ChLinkNodeSetFrameRigid.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChLoaderHeatMovingSource.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalStress.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressOgden.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/functions/ChFunctionConst.h"
#include "chrono/physics/ChLinkMotorLinearForce.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"

#include <Eigen/Eigenvalues>

using namespace omp;

static MpSolid& MpPart(OmpSys* s, int id) {
    if (id < 0 || id >= (int)s->mp.size())
        throw std::runtime_error("invalid multiphysics part id");
    return s->mp[id];
}

// ---------------------------------------------------------------------------- 1. materials

int omp_mp_material_set(OmpSys* s, int solid, int kind, const double* p, int np) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    std::shared_ptr<ChMaterial3DStress> mat;
    double rho = 0;
    if (kind == 0) {
        // J2: p = [rho, E, nu, sigma_y, H_iso, sigma_inf, delta, H_kin, (strain formulation: 0 Green-Lagrange, 1 Hencky)]
        if (np < 8)
            throw std::runtime_error("J2 plasticity needs 8 parameters");
        if (!(p[3] > 0))
            throw std::runtime_error("J2 plasticity: the yield stress must be positive");
        const bool hencky = np > 8 && p[8] > 0.5;
        if (hencky && p[7] != 0)
            throw std::runtime_error("J2 plasticity: kinematic hardening is not available with the finite strain (logarithmic) measure");
        auto m = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(p[1], p[2], p[3]);
        if (hencky)
            m->SetStrainFormulation(ChMaterial3DStressPlasticJ2::StrainFormulation::Hencky);
        m->SetIsotropicHardeningModulus(p[4]);
        // sigma_inf <= sigma_y or delta <= 0: no Voce term
        if (p[5] > p[3] && p[6] > 0)
            m->SetSaturationHardening(p[5], p[6]);
        m->SetKinematicHardeningModulus(p[7]);
        rho = p[0];
        mat = m;
    } else if (kind == 1) {
        // Mooney-Rivlin: p = [rho, C10, C01, kappa]
        if (np < 4)
            throw std::runtime_error("Mooney-Rivlin needs 4 parameters");
        if (!(p[1] + p[2] > 0) || !(p[3] > 0))
            throw std::runtime_error("Mooney-Rivlin: C10 + C01 and the bulk modulus must be positive");
        auto m = chrono_types::make_shared<ChMaterial3DStressOgden>();
        m->SetAsMooneyRivlin(p[1], p[2], p[3]);
        rho = p[0];
        mat = m;
    } else if (kind == 2) {
        // Ogden: p = [rho, kappa, mu_1, alpha_1, mu_2, alpha_2, ...] (W = sum mu_i / alpha_i (sum_j lambda_j^alpha_i - 3))
        if (np < 4 || (np - 2) % 2 != 0)
            throw std::runtime_error("Ogden needs rho, kappa and pairs (mu, alpha)");
        auto m = chrono_types::make_shared<ChMaterial3DStressOgden>();
        m->CoefficientsMu().clear();
        m->CoefficientsAlpha().clear();
        for (int i = 2; i + 1 < np; i += 2) {
            if (!(p[i] * p[i + 1] > 0))
                throw std::runtime_error("Ogden: every pair needs mu * alpha > 0");
            m->CoefficientsMu().push_back(p[i]);
            m->CoefficientsAlpha().push_back(p[i + 1]);
        }
        m->SetKappa(p[1]);
        rho = p[0];
        mat = m;
    } else if (kind == 3) {
        return omp_mp_add_jc(s, solid, p, np);
    } else if (kind == 4) {
        return omp_mp_add_prony(s, solid, p, np);
    } else {
        throw std::runtime_error("unknown solid material kind");
    }
    mat->SetDensity(rho);
    // The per-point data of the material (plastic state) is allocated when the model is set up: replace the material
    // before the first step
    if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        if (kind != 0)
            throw std::runtime_error("thermo-elastic parts support the J2 plastic material only");
        td->material_thermalstress->material_stress = mat;
        td->material_thermalstress->SetDensity(rho);
    } else if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        d->material = mat;
    } else {
        throw std::runtime_error("this multiphysics part has no deformation field");
    }
    if (kind == 0)
        s->has_plasticity = true;
    else if (kind == 1 || kind == 2)
        ms.hyperelastic = true;
    return 0;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 1b. Johnson-Cook & Prony materials

namespace {

// Per-material-point state for OmpMaterial3DStressJohnsonCook.
class OmpFieldDataJohnsonCook : public ChFieldDataStateless {
  public:
    ChMatrix33d Cp_inv = ChMatrix33d::Identity();
    double alpha = 0.0;
    double temp = 298.0;
    double w_p = 0.0;
    double damage = 0.0;

    ChMatrix33d Cp_inv_trial = ChMatrix33d::Identity();
    double alpha_trial = 0.0;
    double temp_trial = 298.0;
    double dw_p_trial = 0.0;
    double damage_trial = 0.0;

    explicit OmpFieldDataJohnsonCook(double t_init_k) : temp(t_init_k), temp_trial(t_init_k) {}
};

// 3D J2 radial-return viscoplasticity with Johnson-Cook strain hardening, strain-rate sensitivity,
// thermal softening, adiabatic Taylor-Quinney heating, and optional cumulative fracture damage.
// Formulation: Simo (1992) multiplicative finite-strain plasticity with unimodular plastic metric
//   C_p^{-1} (det C_p^{-1} = 1) and polyconvex volumetric energy
//   Psi_vol(J) = 0.25 * kappa * (J^2 - 1 - 2 * ln(J)),  tau_vol = 0.5 * kappa * (J^2 - 1),
// using trial elastic tensor A_tr = C^{1/2} C_{p,n}^{-1} C^{1/2} (isospectral with b_e^{tr}) and
// exponential-map update of C_p^{-1}.
// Flow stress [Pa]:
//   sigma_y = (A + B * eps_p^n) * (1 + C * ln(max(1, edot_p / edot_0))) * (1 - T*^m)
//   T* = clamp((T - T_ref) / (T_melt - T_ref), 0, 1)
// Adiabatic heating: dT = beta_tq * sigma_eq * d_eps_p / (rho * cp).
class OmpMaterial3DStressJohnsonCook : public ChMaterial3DStress {
  public:
    struct Params {
        double rho = 8960.0;
        double E = 124e9;
        double nu = 0.34;
        double A = 90e6;
        double B = 292e6;
        double n = 0.31;
        double C = 0.025;
        double m = 1.09;
        double eps_dot_0 = 1.0;
        double t_ref_k = 298.0;
        double t_melt_k = 1356.0;
        double cp = 383.0;
        double beta_tq = 0.90;
        bool has_damage = false;
        double d_damage[5] = {0, 0, 0, 0, 0};
    };

    OmpMaterial3DStressJohnsonCook(const Params& p, const double* dt_ptr) : m_p(p), m_dt_ptr(dt_ptr) {
        SetDensity(p.rho);
    }

    double HomologousTemp(double T) const {
        const double denom = std::max(m_p.t_melt_k - m_p.t_ref_k, 1.0);
        return std::max(0.0, std::min(1.0, (T - m_p.t_ref_k) / denom));
    }

    double FlowStress(double eps_p, double eps_dot_p, double T) const {
        const double ep = std::max(0.0, eps_p);
        const double strain_term = m_p.A + m_p.B * std::pow(ep, m_p.n);
        const double ed_star = std::max(1.0, eps_dot_p / std::max(m_p.eps_dot_0, 1e-12));
        const double rate_term = 1.0 + m_p.C * std::log(ed_star);
        const double t_star = HomologousTemp(T);
        const double thermal_term = std::max(0.0, 1.0 - std::pow(t_star, m_p.m));
        return strain_term * rate_term * thermal_term;
    }

    double FractureStrain(double tri, double eps_dot_p, double T) const {
        const double tc = std::max(-2.0, std::min(3.0, tri));
        const double t1 = std::max(1e-4, m_p.d_damage[0] + m_p.d_damage[1] * std::exp(m_p.d_damage[2] * tc));
        const double ed_star = std::max(1.0, eps_dot_p / std::max(m_p.eps_dot_0, 1e-12));
        const double t2 = std::max(0.1, 1.0 + m_p.d_damage[3] * std::log(ed_star));
        const double t3 = std::max(0.1, 1.0 + m_p.d_damage[4] * HomologousTemp(T));
        return t1 * t2 * t3;
    }

    bool IsSpatialVelocityGradientNeeded() const override { return false; }

    std::unique_ptr<ChFieldData> CreateMaterialPointData() const override {
        return std::make_unique<OmpFieldDataJohnsonCook>(m_p.t_ref_k);
    }

    void ComputeStress(ChStressTensor<>& S_stress,
                       const ChMatrix33d& F,
                       const ChMatrix33d*,
                       ChFieldData* data_per_point,
                       ChElementData*) override {
        EvalStressFromC(F.transpose() * F, dynamic_cast<OmpFieldDataJohnsonCook*>(data_per_point), S_stress, true);
    }

    void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C_tan,
                               ChMatrixNM<double, 6, 6>* D,
                               const ChMatrix33d& F,
                               const ChMatrix33d*,
                               ChFieldData* data_per_point,
                               ChElementData*) override {
        if (D)
            D->setZero();
        const ChMatrix33d C_def = 0.5 * (F.transpose() * F + (F.transpose() * F).transpose());
        auto* d = dynamic_cast<OmpFieldDataJohnsonCook*>(data_per_point);

        // Central finite difference in Chrono Voigt order (xx, yy, zz, yz, xz, xy) with work-conjugate
        // engineering shear scaling: dE_ii = dC_ii / 2, d(2*E_ij) = dC_ij (i != j).
        const int vi[6] = {0, 1, 2, 1, 0, 0};
        const int vj[6] = {0, 1, 2, 2, 2, 1};
        const double eps = 1e-6;
        C_tan.setZero();
        for (int j = 0; j < 6; ++j) {
            const double scale = std::max(1.0, std::abs(C_def(vi[j], vj[j])));
            const double h = eps * scale;
            ChMatrix33d Cp = C_def;
            ChMatrix33d Cm = C_def;
            Cp(vi[j], vj[j]) += h;
            Cm(vi[j], vj[j]) -= h;
            if (vi[j] != vj[j]) {
                Cp(vj[j], vi[j]) += h;
                Cm(vj[j], vi[j]) -= h;
            }
            ChStressTensor<> st_p, st_m;
            EvalStressFromC(Cp, d, st_p, false);
            EvalStressFromC(Cm, d, st_m, false);
            const double inv_de = (vi[j] == vj[j]) ? (1.0 / h) : (0.5 / h);
            C_tan.col(j) = (ChVectorN<double, 6>(st_p) - ChVectorN<double, 6>(st_m)) * inv_de;
        }
        C_tan = 0.5 * (C_tan + C_tan.transpose()).eval();
    }

    void ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData*, const double time) override {
        if (m_has_time && time > m_last_time)
            m_fallback_dt = time - m_last_time;
        m_last_time = time;
        m_has_time = true;
        auto* d = dynamic_cast<OmpFieldDataJohnsonCook*>(data_per_point);
        if (!d)
            return;
        d->Cp_inv = d->Cp_inv_trial;
        d->alpha = d->alpha_trial;
        d->temp = d->temp_trial;
        d->w_p += d->dw_p_trial;
        d->dw_p_trial = 0.0;
        d->damage = d->damage_trial;
    }

  private:
    double ActiveDt() const {
        if (m_dt_ptr && *m_dt_ptr > 0.0 && std::isfinite(*m_dt_ptr))
            return *m_dt_ptr;
        return m_fallback_dt;
    }

    void EvalStressFromC(const ChMatrix33d& C_in,
                         OmpFieldDataJohnsonCook* data,
                         ChStressTensor<>& S_stress,
                         bool update_trial) const {
        const double mu = m_p.E / (2.0 * (1.0 + m_p.nu));
        const double kappa = m_p.E / (3.0 * (1.0 - 2.0 * m_p.nu));
        const double sqrt23 = std::sqrt(2.0 / 3.0);
        const double sqrt32 = std::sqrt(1.5);

        ChMatrix33d Cp_inv_n = ChMatrix33d::Identity();
        double alpha_n = 0.0;
        double temp_n = m_p.t_ref_k;
        double damage_n = 0.0;
        if (data) {
            Cp_inv_n = data->Cp_inv;
            alpha_n = data->alpha;
            temp_n = data->temp;
            damage_n = data->damage;
        }

        if (m_p.has_damage && damage_n >= 1.0) {
            S_stress.setZero();
            if (data && update_trial) {
                data->Cp_inv_trial = Cp_inv_n;
                data->alpha_trial = alpha_n;
                data->temp_trial = temp_n;
                data->dw_p_trial = 0.0;
                data->damage_trial = 1.0;
            }
            return;
        }

        const ChMatrix33d C_sym = 0.5 * (C_in + C_in.transpose());
        if (!C_sym.allFinite()) {
            S_stress.setZero();
            return;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_c(C_sym);
        if (eig_c.info() != Eigen::Success) {
            S_stress.setZero();
            return;
        }
        Eigen::Vector3d c_val, sc, isc, ic;
        for (int k = 0; k < 3; ++k) {
            c_val(k) = std::max(eig_c.eigenvalues()(k), 1e-8);
            sc(k) = std::sqrt(c_val(k));
            isc(k) = 1.0 / sc(k);
            ic(k) = 1.0 / c_val(k);
        }
        const double J = sc(0) * sc(1) * sc(2);
        const Eigen::Matrix3d Vc = eig_c.eigenvectors();
        const Eigen::Matrix3d C_half = Vc * sc.asDiagonal() * Vc.transpose();
        const Eigen::Matrix3d C_inv_half = Vc * isc.asDiagonal() * Vc.transpose();
        const Eigen::Matrix3d C_inv = Vc * ic.asDiagonal() * Vc.transpose();

        // Elastic trial tensor A_tr = C^{1/2} C_{p,n}^{-1} C^{1/2} (isospectral with b_e^{tr}).
        const Eigen::Matrix3d A_raw = C_half * Cp_inv_n * C_half;
        const Eigen::Matrix3d A_tr = 0.5 * (A_raw + A_raw.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_a(A_tr);
        if (eig_a.info() != Eigen::Success) {
            S_stress.setZero();
            return;
        }
        Eigen::Vector3d le2, ee;
        for (int k = 0; k < 3; ++k) {
            le2(k) = std::max(eig_a.eigenvalues()(k), 1e-8);
            ee(k) = 0.5 * std::log(le2(k));
        }
        const Eigen::Matrix3d Qa = eig_a.eigenvectors();
        const double ee_mean = (ee(0) + ee(1) + ee(2)) / 3.0;
        const Eigen::Vector3d tau_tr = 2.0 * mu * (ee - Eigen::Vector3d::Constant(ee_mean));
        const double xi_norm = tau_tr.norm();
        const double seq_tr = sqrt32 * xi_norm;
        const double tau_vol = 0.5 * kappa * (J * J - 1.0);

        double alpha = alpha_n;
        double temp = temp_n;
        double damage = damage_n;
        double dw_p = 0.0;
        ChMatrix33d Cp_inv = Cp_inv_n;
        Eigen::Vector3d tau_dev = tau_tr;

        const double dt = ActiveDt();
        const double inv_rho_cp =
            (m_p.beta_tq > 0.0 && m_p.rho * m_p.cp > 0.0) ? (m_p.beta_tq / (m_p.rho * m_p.cp)) : 0.0;
        const double sig_y0 = FlowStress(alpha_n, m_p.eps_dot_0, temp_n);

        if (std::isfinite(seq_tr) && seq_tr > sig_y0 && xi_norm > 1e-18) {
            const Eigen::Vector3d n_vec = tau_tr / xi_norm;
            auto eval_g = [&](double dp, double& sig_cand, double& t_new) -> double {
                sig_cand = std::max(0.0, seq_tr - 3.0 * mu * dp);
                t_new = temp_n + sig_cand * dp * inv_rho_cp;
                const double ed_p = (dt > 0.0) ? (dp / dt) : m_p.eps_dot_0;
                const double sy = FlowStress(alpha_n + dp, ed_p, t_new);
                return sig_cand - sy;
            };
            double lo = 0.0;
            double hi = seq_tr / (3.0 * mu);
            double sig_c = 0.0, t_c = temp_n;
            for (int iter = 0; iter < 56; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (eval_g(mid, sig_c, t_c) > 0.0)
                    lo = mid;
                else
                    hi = mid;
                if (hi - lo <= 1e-14 * (1.0 + hi))
                    break;
            }
            const double dalpha = 0.5 * (lo + hi);
            eval_g(dalpha, sig_c, temp);
            const double dgamma = dalpha / sqrt23;
            alpha = alpha_n + dalpha;
            tau_dev = tau_tr - (2.0 * mu * dgamma) * n_vec;
            dw_p = sig_c * dalpha;

            if (data && update_trial) {
                Eigen::Vector3d le2_new;
                for (int k = 0; k < 3; ++k)
                    le2_new(k) = le2(k) * std::exp(-2.0 * dgamma * n_vec(k));
                const Eigen::Matrix3d A_new = Qa * le2_new.asDiagonal() * Qa.transpose();
                const Eigen::Matrix3d cpi_raw = C_inv_half * A_new * C_inv_half;
                ChMatrix33d cpi_sym = 0.5 * (cpi_raw + cpi_raw.transpose());
                const double det_cpi = cpi_sym.determinant();
                if (std::isfinite(det_cpi) && det_cpi > 1e-12)
                    Cp_inv = std::pow(det_cpi, -1.0 / 3.0) * cpi_sym;
            }

            if (m_p.has_damage) {
                const double p_cauchy = tau_vol / std::max(J, 1e-4);
                const double tri = p_cauchy / std::max(sig_c, 1.0);
                const double ed_p = (dt > 0.0) ? (dalpha / dt) : m_p.eps_dot_0;
                damage = std::min(1.0, damage_n + dalpha / FractureStrain(tri, ed_p, temp));
            }
        }

        const Eigen::Matrix3d Tau_corot = Qa * tau_dev.asDiagonal() * Qa.transpose();
        const Eigen::Matrix3d S_raw = tau_vol * C_inv + C_inv_half * Tau_corot * C_inv_half;
        const ChMatrix33d S_mat = 0.5 * (S_raw + S_raw.transpose());
        S_stress.ConvertFromMatrix(S_mat);
        if (data && update_trial) {
            data->Cp_inv_trial = Cp_inv;
            data->alpha_trial = alpha;
            data->temp_trial = temp;
            data->dw_p_trial = dw_p;
            data->damage_trial = damage;
        }
    }

    Params m_p;
    const double* m_dt_ptr = nullptr;
    double m_last_time = 0.0;
    double m_fallback_dt = 0.0;
    bool m_has_time = false;
};

// Per-material-point state for OmpMaterial3DStressProny (1-term deviatoric Maxwell overstress branch).
class OmpFieldDataProny : public ChFieldDataStateless {
  public:
    ChMatrix33d Q = ChMatrix33d::Zero();
    ChMatrix33d S_iso_prev = ChMatrix33d::Zero();
    ChMatrix33d Q_trial = ChMatrix33d::Zero();
    ChMatrix33d S_iso_trial = ChMatrix33d::Zero();
};

// Finite-strain compressible Mooney-Rivlin (Neo-Hookean for C01 = 0) hyperelasticity coupled with
// a 1-term Prony deviatoric Maxwell viscoelastic branch integrated by the Simo (1987) / Holzapfel
// exponential midpoint update:
//   W_inf(C) = C10 * (I1_bar - 3) + C01 * (I2_bar - 3) + 0.5 * kappa * (J - 1)^2
//   Q_{n+1}  = exp(-dt/tau1) * Q_n + exp(-dt/(2*tau1)) * g1 * (S_iso_inf(C_{n+1}) - S_iso_inf(C_n))
//   S_{n+1}  = S_vol(C_{n+1}) + S_iso_inf(C_{n+1}) + Q_{n+1}
class OmpMaterial3DStressProny : public ChMaterial3DStress {
  public:
    OmpMaterial3DStressProny(double rho, double c10, double c01, double kappa, double g1, double tau1,
                            const double* dt_ptr)
        : m_c10(c10), m_c01(c01), m_kappa(kappa), m_g1(g1), m_tau1(tau1), m_dt_ptr(dt_ptr) {
        SetDensity(rho);
    }

    bool IsSpatialVelocityGradientNeeded() const override { return false; }

    std::unique_ptr<ChFieldData> CreateMaterialPointData() const override {
        return std::make_unique<OmpFieldDataProny>();
    }

    void ComputeStress(ChStressTensor<>& S_stress,
                       const ChMatrix33d& F,
                       const ChMatrix33d*,
                       ChFieldData* data_per_point,
                       ChElementData*) override {
        const ChMatrix33d C_def = F.transpose() * F;
        ChMatrix33d S_vol, S_iso;
        EvalEquilibrium(C_def, S_vol, S_iso);

        ChMatrix33d Q_new = ChMatrix33d::Zero();
        auto* d = dynamic_cast<OmpFieldDataProny*>(data_per_point);
        const double dt = ActiveDt();
        if (d) {
            if (dt > 0.0 && m_tau1 > 0.0) {
                const double e_full = std::exp(-dt / m_tau1);
                const double e_half = std::exp(-0.5 * dt / m_tau1);
                Q_new = e_full * d->Q + (e_half * m_g1) * (S_iso - d->S_iso_prev);
            } else {
                Q_new = d->Q + m_g1 * (S_iso - d->S_iso_prev);
            }
            d->Q_trial = Q_new;
            d->S_iso_trial = S_iso;
        } else if (m_g1 > 0.0) {
            const double e_half = (dt > 0.0 && m_tau1 > 0.0) ? std::exp(-0.5 * dt / m_tau1) : 1.0;
            Q_new = (e_half * m_g1) * S_iso;
        }
        const ChMatrix33d S_tot = S_vol + S_iso + Q_new;
        S_stress.ConvertFromMatrix(S_tot);
    }

    void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C_tan,
                               ChMatrixNM<double, 6, 6>* D,
                               const ChMatrix33d& F,
                               const ChMatrix33d*,
                               ChFieldData*,
                               ChElementData*) override {
        if (D)
            D->setZero();
        const ChMatrix33d C_def = 0.5 * (F.transpose() * F + (F.transpose() * F).transpose());
        const double dt = ActiveDt();
        const double e_half = (dt > 0.0 && m_tau1 > 0.0) ? std::exp(-0.5 * dt / m_tau1) : 1.0;
        const double iso_scale = 1.0 + m_g1 * e_half;

        auto eval_voigt = [&](const ChMatrix33d& Cm) -> ChVectorN<double, 6> {
            ChMatrix33d Sv, Si;
            EvalEquilibrium(Cm, Sv, Si);
            ChStressTensor<> st;
            const ChMatrix33d S_eff = Sv + iso_scale * Si;
            st.ConvertFromMatrix(S_eff);
            return st;
        };

        // Central finite difference in Chrono Voigt order (xx, yy, zz, yz, xz, xy) with work-conjugate
        // engineering shear scaling: dE_ii = dC_ii / 2, d(2*E_ij) = dC_ij (i != j).
        const int vi[6] = {0, 1, 2, 1, 0, 0};
        const int vj[6] = {0, 1, 2, 2, 2, 1};
        const double eps = 1e-6;
        C_tan.setZero();
        for (int j = 0; j < 6; ++j) {
            const double scale = std::max(1.0, std::abs(C_def(vi[j], vj[j])));
            const double h = eps * scale;
            ChMatrix33d Cp = C_def;
            ChMatrix33d Cm = C_def;
            Cp(vi[j], vj[j]) += h;
            Cm(vi[j], vj[j]) -= h;
            if (vi[j] != vj[j]) {
                Cp(vj[j], vi[j]) += h;
                Cm(vj[j], vi[j]) -= h;
            }
            const ChVectorN<double, 6> sp = eval_voigt(Cp);
            const ChVectorN<double, 6> sm = eval_voigt(Cm);
            // For i == j: delta E_ii = h -> dS/dE = (sp - sm) / h.
            // For i != j: delta (2*E_ij) = 2*h -> dS/d(2*E_ij) = (sp - sm) / (2*h).
            const double inv_de = (vi[j] == vj[j]) ? (1.0 / h) : (0.5 / h);
            C_tan.col(j) = (sp - sm) * inv_de;
        }
        C_tan = 0.5 * (C_tan + C_tan.transpose()).eval();
    }

    void ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData*, const double time) override {
        if (m_has_time && time > m_last_time)
            m_fallback_dt = time - m_last_time;
        m_last_time = time;
        m_has_time = true;
        auto* d = dynamic_cast<OmpFieldDataProny*>(data_per_point);
        if (!d)
            return;
        d->Q = d->Q_trial;
        d->S_iso_prev = d->S_iso_trial;
    }

  private:
    double ActiveDt() const {
        if (m_dt_ptr && *m_dt_ptr > 0.0 && std::isfinite(*m_dt_ptr))
            return *m_dt_ptr;
        return m_fallback_dt;
    }

    void EvalEquilibrium(const ChMatrix33d& C_in, ChMatrix33d& S_vol, ChMatrix33d& S_iso) const {
        const ChMatrix33d C = 0.5 * (C_in + C_in.transpose());
        const double detC = C.determinant();
        if (!(detC > 1e-18) || !std::isfinite(detC)) {
            S_vol.setZero();
            S_iso.setZero();
            return;
        }
        const double J = std::sqrt(detC);
        const ChMatrix33d C_inv = C.inverse();
        const ChMatrix33d I = ChMatrix33d::Identity();
        const double I1 = C.trace();
        const double trC2 = (C * C).trace();
        const double I2 = 0.5 * (I1 * I1 - trC2);
        const double Jm23 = std::pow(J, -2.0 / 3.0);
        const double I1_bar = Jm23 * I1;
        const double I2_bar = Jm23 * Jm23 * I2;

        S_vol = (m_kappa * (J - 1.0) * J) * C_inv;
        S_iso = (2.0 * Jm23) * ((m_c10 + m_c01 * Jm23 * I1) * I - (m_c01 * Jm23) * C -
                                ((m_c10 * I1_bar + 2.0 * m_c01 * I2_bar) / 3.0) * C_inv);
    }

    double m_c10;
    double m_c01;
    double m_kappa;
    double m_g1;
    double m_tau1;
    const double* m_dt_ptr = nullptr;
    double m_last_time = 0.0;
    double m_fallback_dt = 0.0;
    bool m_has_time = false;
};

}  // namespace

static int AttachMpMaterial(OmpSys* s, int solid, std::shared_ptr<ChMaterial3DStress> mat, double rho, bool is_plastic,
                            bool is_hyper) {
    auto& ms = MpPart(s, solid);
    mat->SetDensity(rho);
    if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        if (!is_plastic)
            throw std::runtime_error("thermo-elastic parts support plastic stress materials only");
        td->material_thermalstress->material_stress = mat;
        td->material_thermalstress->SetDensity(rho);
    } else if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        d->material = mat;
    } else {
        throw std::runtime_error("this multiphysics part has no deformation field");
    }
    if (is_plastic)
        s->has_plasticity = true;
    if (is_hyper)
        ms.hyperelastic = true;
    return 0;
}

int omp_mp_add_jc(OmpSys* s, int solid, const double* p, int np) {
    OMP_TRY
    if (!s || !p || np < 13)
        throw std::runtime_error(
            "Johnson-Cook material needs 13 parameters [rho, E, nu, A, B, n, C, m, edot0, Tref, Tmelt, cp, beta_tq]");
    if (!(p[0] > 0.0) || !(p[1] > 0.0) || !(p[3] > 0.0))
        throw std::runtime_error("Johnson-Cook: rho, E, and A must be positive");
    OmpMaterial3DStressJohnsonCook::Params jc;
    jc.rho = p[0];
    jc.E = p[1];
    jc.nu = p[2];
    jc.A = p[3];
    jc.B = p[4];
    jc.n = p[5];
    jc.C = p[6];
    jc.m = p[7];
    jc.eps_dot_0 = p[8];
    jc.t_ref_k = p[9];
    jc.t_melt_k = p[10];
    jc.cp = p[11];
    jc.beta_tq = p[12];
    if (np >= 18) {
        jc.has_damage = true;
        for (int k = 0; k < 5; ++k)
            jc.d_damage[k] = p[13 + k];
    }
    auto mat = chrono_types::make_shared<OmpMaterial3DStressJohnsonCook>(jc, &s->step_dt);
    return AttachMpMaterial(s, solid, mat, jc.rho, true, false);
    OMP_CATCH(-1)
}

int omp_mp_add_prony(OmpSys* s, int solid, const double* p, int np) {
    OMP_TRY
    if (!s || !p || np < 6)
        throw std::runtime_error("Prony viscoelastic material needs 6 parameters [rho, C10, C01, kappa, g1, tau1]");
    if (!(p[0] > 0.0) || !(p[1] + p[2] > 0.0) || !(p[3] > 0.0) || p[4] < 0.0 || !(p[5] > 0.0))
        throw std::runtime_error("Prony: require rho>0, C10+C01>0, kappa>0, g1>=0, tau1>0");
    auto mat = chrono_types::make_shared<OmpMaterial3DStressProny>(p[0], p[1], p[2], p[3], p[4], p[5], &s->step_dt);
    return AttachMpMaterial(s, solid, mat, p[0], false, true);
    OMP_CATCH(-1)
}

// Mean equivalent plastic strain of the material points of each element (committed at the end of the last step);
// 0 for elastic materials. Returns the number of elements written.
int omp_mp_plastic_strain(OmpSys* s, int solid, double* out, int max) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    int n = std::min((int)ms.elems.size(), max);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
    for (int e = 0; e < n; e++) {
        out[e] = 0;
        std::vector<std::unique_ptr<ChFieldData>>* pts = nullptr;
        if (d)
            pts = &d->ElementData(ms.elems[e]).matpoints_data;
        else if (td)
            pts = &td->ElementData(ms.elems[e]).matpoints_data;
        if (!pts || pts->empty())
            continue;
        double sum = 0;
        for (auto& pt : *pts) {
            if (auto pd = dynamic_cast<ChFieldDataPlasticJ2*>(pt.get()))
                sum += pd->GetAccumulatedPlasticStrain();
            else if (auto jc = dynamic_cast<OmpFieldDataJohnsonCook*>(pt.get()))
                sum += jc->alpha;
        }
        out[e] = sum / pts->size();
    }
    return n;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 2. RBE3

static std::vector<std::shared_ptr<ChNodeFEAxyz>> XyzNodes(OmpSys* s, const int* nodes, int n) {
    std::vector<std::shared_ptr<ChNodeFEAxyz>> list;
    if (n > 0 && !nodes)
        throw std::runtime_error("null node array in a distributing coupling");
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in a distributing coupling");
        auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[nodes[i]]);
        if (!nx)
            throw std::runtime_error(
                "a distributing (RBE3) coupling needs translational nodes (solid parts with corotational / ANCF elements, "
                "or the corner nodes of a shell or beam mesh without rotations)");
        list.push_back(nx);
    }
    return list;
}

// Distributing coupling (RBE3) supporting both 3-DOF ChNodeFEAxyz and 6-DOF ChNodeFEAxyzrot nodes
// (or a mixture of both). Uses the same weighted centroid and least-squares best-fit rotation
// constraints as ChLinkNodeSetFrame:
//   C_trans = R^T (sum w_i x_i - p) - d_c = 0
//   C_rot   = J^-1 sum w_i r0_i x (R^T (x_i - p)) = 0
// leaving each node's local relative displacements and (for 6-DOF nodes) local rotations free.
class OmpLinkNodeSetFrameMixed : public ChLinkBase {
  public:
    OmpLinkNodeSetFrameMixed() : m_dc(VNULL), m_react_force(VNULL), m_react_torque(VNULL) { m_Jinv.setIdentity(); }
    OmpLinkNodeSetFrameMixed(const OmpLinkNodeSetFrameMixed& other)
        : ChLinkBase(other),
          m_nodes(other.m_nodes),
          m_weights(other.m_weights),
          m_r0(other.m_r0),
          m_dc(other.m_dc),
          m_Jinv(other.m_Jinv),
          m_body(other.m_body),
          m_react_force(other.m_react_force),
          m_react_torque(other.m_react_torque) {
        for (int k = 0; k < 6; ++k)
            m_constraints[k] = other.m_constraints[k];
    }
    OmpLinkNodeSetFrameMixed* Clone() const override { return new OmpLinkNodeSetFrameMixed(*this); }

    struct NodeRef {
        std::shared_ptr<ChNodeFEAxyz> xyz;
        std::shared_ptr<ChNodeFEAxyzrot> rot;
        ChVector3d Pos() const { return xyz ? xyz->GetPos() : rot->GetPos(); }
        ChVariables& Vars() const { return xyz ? static_cast<ChVariables&>(xyz->Variables()) : static_cast<ChVariables&>(rot->Variables()); }
        int Dof() const { return xyz ? 3 : 6; }
    };

    void Initialize(const std::vector<NodeRef>& nodes,
                    std::shared_ptr<ChBodyFrame> reference,
                    const std::vector<double>& weights = {}) {
        if (!reference)
            throw std::invalid_argument("RBE3 coupling: no reference frame");
        if (nodes.size() < 3)
            throw std::invalid_argument("RBE3 coupling: at least three nodes are needed");
        if (!weights.empty() && weights.size() != nodes.size())
            throw std::invalid_argument("RBE3 coupling: number of weights differs from number of nodes");
        std::vector<double> w_norm(nodes.size(), 1.0);
        if (!weights.empty())
            w_norm = weights;
        double wsum = 0.0;
        for (double w : w_norm) {
            if (!(w > 0.0))
                throw std::invalid_argument("RBE3 coupling: weights must be positive");
            wsum += w;
        }
        for (double& w : w_norm)
            w /= wsum;

        ChMatrix33d RT = reference->GetRotMat().transpose();
        ChVector3d centroid = VNULL;
        for (size_t i = 0; i < nodes.size(); ++i)
            centroid += w_norm[i] * nodes[i].Pos();
        std::vector<ChVector3d> r0(nodes.size());
        ChMatrix33d J;
        J.setZero();
        for (size_t i = 0; i < nodes.size(); ++i) {
            r0[i] = RT * (nodes[i].Pos() - centroid);
            J += w_norm[i] * (r0[i].Length2() * ChMatrix33d::Identity() - r0[i].eigen() * r0[i].eigen().transpose());
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(J);
        if (!(eig.eigenvalues()(0) > 1e-10 * eig.eigenvalues()(2)))
            throw std::invalid_argument("RBE3 coupling: the nodes are collinear");

        m_nodes = nodes;
        m_body = std::move(reference);
        m_weights = std::move(w_norm);
        m_r0 = std::move(r0);
        m_dc = RT * (centroid - m_body->GetPos());
        m_Jinv = J.inverse();

        std::vector<ChVariables*> vars;
        vars.reserve(m_nodes.size() + 1);
        for (auto& nd : m_nodes)
            vars.push_back(&nd.Vars());
        vars.push_back(&m_body->Variables());
        for (int k = 0; k < 6; ++k)
            m_constraints[k].SetVariables(vars);
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override {
        unsigned int c = 7;
        for (const auto& nd : m_nodes)
            c += nd.xyz ? 3u : 7u;
        return c;
    }
    unsigned int GetNumConstraintsBilateral() override { return 6; }
    const ChVector3d& GetReactionForce() const { return m_react_force; }
    const ChVector3d& GetReactionTorque() const { return m_react_torque; }
    ChWrenchd GetReaction1() const override { return {m_react_force, m_react_torque}; }
    ChWrenchd GetReaction2() const override { return {-m_react_force, -m_react_torque}; }
    ChVector3d GetCentroid() const {
        ChVector3d c = VNULL;
        for (size_t i = 0; i < m_nodes.size(); ++i)
            c += m_weights[i] * m_nodes[i].Pos();
        return c;
    }
    ChVectorN<double, 6> ComputeConstraintViolation() const {
        ChMatrix33d RT = m_body->GetRotMat().transpose();
        ChVector3d translation = RT * (GetCentroid() - m_body->GetPos()) - m_dc;
        ChVector3d moment = VNULL;
        for (size_t i = 0; i < m_nodes.size(); ++i)
            moment += m_weights[i] * Vcross(m_r0[i], RT * (m_nodes[i].Pos() - m_body->GetPos()));
        ChVector3d rotation = m_Jinv * moment.eigen();
        ChVectorN<double, 6> res;
        res << translation.eigen(), rotation.eigen();
        return res;
    }
    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorDynamic<> out(6);
        out = ComputeConstraintViolation();
        return out;
    }
    ChFramed GetFrame1Abs() const override { return ChFramed(GetCentroid(), m_body->GetRot()); }
    ChFramed GetFrame2Abs() const override { return ChFramed(m_body->TransformPointLocalToParent(m_dc), m_body->GetRot()); }
    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        L.segment(off_L + 0, 3) = m_react_force.eigen();
        L.segment(off_L + 3, 3) = m_react_torque.eigen();
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        m_react_force = L.segment(off_L + 0, 3);
        m_react_torque = L.segment(off_L + 3, 3);
    }
    void IntLoadResidual_CqL(const unsigned int off_L, ChVectorDynamic<>& R, const ChVectorDynamic<>& L, const double c) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 6; ++k)
            m_constraints[k].AddJacobianTransposedTimesScalarInto(R, L(off_L + k) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L, ChVectorDynamic<>& Qc, const double c, const double, bool do_clamp, double recovery_clamp) override {
        if (!IsActive())
            return;
        ChVectorN<double, 6> cres = ComputeConstraintViolation() * c;
        for (int k = 0; k < 6; ++k) {
            if (do_clamp)
                cres(k) = std::min(std::max(cres(k), -recovery_clamp), recovery_clamp);
            Qc(off_L + k) += cres(k);
        }
    }
    void IntToDescriptor(const unsigned int, const ChStateDelta&, const ChVectorDynamic<>&, const unsigned int off_L, const ChVectorDynamic<>& L, const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 6; ++k) {
            m_constraints[k].SetLagrangeMultiplier(L(off_L + k));
            m_constraints[k].SetRightHandSide(Qc(off_L + k));
        }
    }
    void IntFromDescriptor(const unsigned int, ChStateDelta&, const unsigned int off_L, ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 6; ++k)
            L(off_L + k) = m_constraints[k].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 6; ++k)
            descriptor.InsertConstraint(&m_constraints[k]);
    }
    void ConstraintsBiReset() override {
        for (int k = 0; k < 6; ++k)
            m_constraints[k].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        ChVectorN<double, 6> res = ComputeConstraintViolation() * factor;
        for (int k = 0; k < 6; ++k) {
            if (do_clamp)
                res(k) = std::min(std::max(res(k), -recovery_clamp), recovery_clamp);
            m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + res(k));
        }
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        if (m_nodes.empty())
            return;
        ChMatrix33d RT = m_body->GetRotMat().transpose();
        const size_t n = m_nodes.size();
        ChStarMatrix33<> rho_c_tilde(RT * (GetCentroid() - m_body->GetPos()));
        ChMatrix33d Jw;
        Jw.setZero();
        ChVector3d r_sum = VNULL;
        for (size_t i = 0; i < n; ++i) {
            ChStarMatrix33<> r_tilde(m_r0[i]);
            ChStarMatrix33<> rho_tilde(RT * (m_nodes[i].Pos() - m_body->GetPos()));
            ChMatrix33d Jx_trans = m_weights[i] * RT;
            ChMatrix33d Jx_rot = m_Jinv * (m_weights[i] * r_tilde) * RT;
            Jw += m_weights[i] * r_tilde * rho_tilde;
            r_sum += m_weights[i] * m_r0[i];
            for (int k = 0; k < 3; ++k) {
                m_constraints[k].Get_Cq_N(i).setZero();
                m_constraints[3 + k].Get_Cq_N(i).setZero();
                m_constraints[k].Get_Cq_N(i).segment(0, 3) = Jx_trans.row(k);
                m_constraints[3 + k].Get_Cq_N(i).segment(0, 3) = Jx_rot.row(k);
            }
        }
        Jw = m_Jinv * Jw;
        ChMatrix33d Jp_trans = -RT;
        ChMatrix33d Jp_rot = -m_Jinv * ChStarMatrix33<>(r_sum) * RT;
        for (int k = 0; k < 3; ++k) {
            m_constraints[k].Get_Cq_N(n).segment(0, 3) = Jp_trans.row(k);
            m_constraints[k].Get_Cq_N(n).segment(3, 3) = rho_c_tilde.row(k);
            m_constraints[3 + k].Get_Cq_N(n).segment(0, 3) = Jp_rot.row(k);
            m_constraints[3 + k].Get_Cq_N(n).segment(3, 3) = Jw.row(k);
        }
    }
    void ConstraintsFetch_react(double factor = 1) override {
        for (int k = 0; k < 3; ++k) {
            m_react_force[k] = m_constraints[k].GetLagrangeMultiplier() * factor;
            m_react_torque[k] = m_constraints[3 + k].GetLagrangeMultiplier() * factor;
        }
    }

  private:
    std::vector<NodeRef> m_nodes;
    std::vector<double> m_weights;
    std::vector<ChVector3d> m_r0;
    ChVector3d m_dc;
    ChMatrix33d m_Jinv;
    std::shared_ptr<ChBodyFrame> m_body;
    ChConstraintNgeneric m_constraints[6];
    ChVector3d m_react_force;
    ChVector3d m_react_torque;
};

// Distributing coupling of the nodes (3-DOF ChNodeFEAxyz and/or 6-DOF ChNodeFEAxyzrot) to the body
// (reference); weights null: equal weights.
// Item: NodeLink subtype 3, read-out = reaction on the reference (force, torque, absolute).
int omp_rbe3_add(OmpSys* s, const int* nodes, int n, const double* weights, int body) {
    OMP_TRY
    std::vector<std::shared_ptr<ChNodeFEAxyz>> xyz_only;
    std::vector<OmpLinkNodeSetFrameMixed::NodeRef> mixed;
    bool has_rot = false;
    mixed.reserve(std::max(0, n));
    if (n > 0 && !nodes)
        throw std::runtime_error("null node array in a distributing coupling");
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in a distributing coupling");
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[nodes[i]])) {
            xyz_only.push_back(nx);
            mixed.push_back({nx, nullptr});
        } else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[nodes[i]])) {
            has_rot = true;
            mixed.push_back({nullptr, nr});
        } else {
            throw std::runtime_error(
                "a distributing (RBE3) coupling needs FE nodes with positions (solid, shell or beam meshes)");
        }
    }
    std::vector<double> w;
    if (weights)
        w.assign(weights, weights + n);
    auto b = s->Body(body);
    if (!has_rot) {
        auto l = chrono_types::make_shared<ChLinkNodeSetFrame>();
        l->Initialize(xyz_only, b, w);
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 3, l);
    }
    auto l = chrono_types::make_shared<OmpLinkNodeSetFrameMixed>();
    l->Initialize(mixed, b, w);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 3, l);
    OMP_CATCH(-1)
}

// Rigid coupling of the nodes to the body (reference): the nodes follow the body as points of it. Translational nodes
// (ChNodeFEAxyz and derived) are tied in position, nodes with rotations (ChNodeFEAxyzrot) in position and rotation.
// mask: 6 flags x, y, z, rx, ry, rz in the body axes (nonzero = constrained, Nastran CM 123456), null = all; the
// rotational flags apply to nodes with rotations only.
// Item: NodeLink subtype 3, read-out = reaction on the reference (force, torque about the body origin, absolute).
int omp_rbe2_add(OmpSys* s, const int* nodes, int n, const int* mask, int body) {
    OMP_TRY
    std::vector<std::shared_ptr<ChNodeFEAxyz>> list;
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> list_rot;
    if (n > 0 && !nodes)
        throw std::runtime_error("null node array in a distributing coupling");
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in a rigid coupling");
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[nodes[i]]))
            list.push_back(nx);
        else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[nodes[i]]))
            list_rot.push_back(nr);
        else
            throw std::runtime_error("a rigid (RBE2) coupling needs FE nodes with positions (solid, shell or beam meshes)");
    }
    auto b = s->Body(body);
    auto l = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    if (mask)
        l->SetConstrainedCoords(mask[0] != 0, mask[1] != 0, mask[2] != 0, mask[3] != 0, mask[4] != 0, mask[5] != 0);
    l->Initialize(list, list_rot, b);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 3, l);
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 3. bolt pretension

// Pretension section between two node sets (the faces of a cut through a bolt shank, side A towards -axis, side B
// towards +axis). Each face is coupled by RBE3 to a light reference body at its centroid. Until t_lock, a force motor
// pulls the faces together with the force `force` * fn(t) (fn < 0: constant); at t_lock the reached length is locked by a
// position motor, which then carries the bolt force (joint diagram: F_bolt = F_pre + phi F_ext until separation).
// Item: MotorLin subtype 10, read-out [gap change, rate, bolt force (tension > 0), power, acceleration].
int omp_bolt_pretension_add(OmpSys* s, const int* nodes_a, int na, const int* nodes_b, int nb, const double axis[3],
                            double force, int fn, double t_lock, double ref_mass) {
    OMP_TRY
    ChVector3d z = ChVector3d(axis[0], axis[1], axis[2]);
    if (z.Length() == 0)
        throw std::runtime_error("bolt pretension: zero axis");
    z.Normalize();
    auto la = XyzNodes(s, nodes_a, na);
    auto lb = XyzNodes(s, nodes_b, nb);
    auto centroid = [](const std::vector<std::shared_ptr<ChNodeFEAxyz>>& l) {
        ChVector3d c = VNULL;
        for (auto& nd : l)
            c += nd->GetPos() / (double)l.size();
        return c;
    };
    ChVector3d ca = centroid(la), cb = centroid(lb);
    double m = ref_mass > 0 ? ref_mass : 1e-3;
    auto ref = [&](const ChVector3d& c) {
        auto b = chrono_types::make_shared<ChBody>();
        b->SetPos(c);
        b->SetMass(m);
        b->SetInertiaXX(ChVector3d(m * 1e-4, m * 1e-4, m * 1e-4));
        s->AddBody(b);
        return b;
    };
    auto ba = ref(ca), bb = ref(cb);
    for (auto [l, b] : {std::make_pair(la, ba), std::make_pair(lb, bb)}) {
        auto c = chrono_types::make_shared<ChLinkNodeSetFrame>();
        c->Initialize(l, b);
        s->sys.Add(c);
        s->AddItem(ItemKind::NodeLink, 3, c);
    }

    // Motor frame at the midpoint, Z = axis. The motor coordinate is the Z offset of body 1 (side A) relative to
    // body 2 (side B); a positive motor force acts on body 1 along +Z, i.e. pulls side A towards side B (bolt tension).
    ChFrame<> frame(0.5 * (ca + cb), QuatFromVec2Vec(VECT_Z, z));
    auto fmot = chrono_types::make_shared<ChLinkMotorLinearForce>();
    fmot->SetGuideConstraint(ChLinkMotorLinear::GuideConstraint::PRISMATIC);
    fmot->Initialize(ba, bb, frame);
    auto fpre = fn >= 0 ? s->Fn(fn) : std::shared_ptr<ChFunction>(chrono_types::make_shared<ChFunctionConst>(1.0));
    auto scaled = chrono_types::make_shared<ChFunctionConst>(0.0);
    fmot->SetMotorFunction(scaled);
    s->sys.Add(fmot);

    auto lock = chrono_types::make_shared<ChLinkMotorLinearPosition>();
    lock->SetGuideConstraint(ChLinkMotorLinear::GuideConstraint::PRISMATIC);
    lock->Initialize(ba, bb, frame);
    auto hold = chrono_types::make_shared<ChFunctionConst>(0.0);
    lock->SetMotorFunction(hold);
    lock->SetDisabled(true);
    s->sys.Add(lock);

    int id = s->AddItem(ItemKind::MotorLin, 10, fmot);
    s->items[id].fn = fpre;
    bool locked = false;
    s->prestep.push_back([s, id, fmot, lock, hold, scaled, fpre, force, t_lock, locked](double t) mutable {
        if (!locked && t >= t_lock) {
            // lock the reached length of the section: the position motor takes over the bolt force
            hold->SetConstant(fmot->GetMotorPos());
            fmot->SetDisabled(true);
            lock->SetDisabled(false);
            s->items[id].obj = lock;
            locked = true;
        }
        if (!locked)
            scaled->SetConstant(force * fpre->GetVal(t));
    });
    return id;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 4. moving 3D heat source & alpha(T)

int omp_mp_moving_heat_source_add(OmpSys* s, int solid, const int* elems, int ne, int kind, const double* params,
                                  int np, const double* waypoints, int n_wp, int int_pts) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    if (!ms.tf)
        throw std::runtime_error("moving heat source requires a temperature field");
    auto lc = s->Loads();

    std::vector<ChLoaderHeatMovingSource::Waypoint> path;
    if (waypoints && n_wp > 0) {
        path.reserve(n_wp);
        for (int k = 0; k < n_wp; ++k) {
            const double* w = waypoints + 8 * k;
            path.push_back({w[0], ChVector3d(w[1], w[2], w[3]), ChVector3d(w[4], w[5], w[6]), w[7]});
        }
    }

    auto loaders = std::make_shared<std::vector<std::shared_ptr<ChLoaderHeatMovingSource>>>();
    for (int i = 0; i < ne; ++i) {
        int ei = elems ? elems[i] : i;
        if (ei < 0 || ei >= (int)ms.elems.size())
            continue;
        auto vol = std::dynamic_pointer_cast<ChFieldElementVolume>(ms.elems[ei]);
        if (!vol)
            continue;
        auto lv = chrono_types::make_shared<ChFieldElementLoadableVolume>(vol, ms.tf);
        auto l = chrono_types::make_shared<ChLoaderHeatMovingSource>(lv, vol, ms.tf, ms.df);
        if (kind == 0) {
            if (np < 7)
                throw std::runtime_error("Goldak heat source needs at least 7 parameters");
            l->SetGoldak(params[0], params[1], params[2], params[3], params[4], params[5], params[6],
                         np > 7 ? (params[7] > 0.5) : true);
        } else if (kind == 1) {
            if (np < 3)
                throw std::runtime_error("Gaussian heat source needs at least 3 parameters");
            l->SetGaussian(params[0], params[1], params[2], np > 3 ? (params[3] > 0.5) : true);
        } else {
            throw std::runtime_error("unknown moving heat source kind");
        }
        if (int_pts >= 1)
            l->SetIntegrationPoints(int_pts);
        if (!path.empty())
            l->SetPath(path);
        lc->Add(l);
        loaders->push_back(l);
    }

    s->prestep.push_back([loaders](double t) {
        for (auto& l : *loaders)
            l->SetTime(t);
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_set_alpha_table(OmpSys* s, int solid, const double* temps, const double* alphas, int n, int mode,
                           double secant_ref_temp) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    if (!td || !td->material_thermalstress)
        throw std::runtime_error("alpha table requires a ChFEModelThermoDeformation part");
    std::vector<double> tv(temps, temps + n), av(alphas, alphas + n);
    if (mode == 1)
        td->material_thermalstress->SetSecantAlphaTable(tv, av, secant_ref_temp);
    else
        td->material_thermalstress->SetAlphaTable(tv, av);
    return 0;
    OMP_CATCH(-1)
}
