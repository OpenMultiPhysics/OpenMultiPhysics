// =============================================================================
// omp_chrono_c1 — Chrono composite shell and plasticity wirings for the omp_chrono bridge:
//   1. Multi-ply composite laminate shells (ChElementShellReissner4,
//      ChElementShellANCF_3423/3443/3833, ChElementShellBST) + concrete J2
//      von Mises elastoplastic shell materials (ChPlasticityReissner and
//      ChPlasticityKirchhoff subclasses).
//   2. Explicit timesteppers (ChTimestepperLeapfrog,
//      ChTimestepperEulerExplicitIIorder, ChTimestepperEulerSemiImplicit)
//      for integrator codes 4, 5, 6.
//   3. HydroChrono ChFsiSystemTDPF time-domain potential-flow FSI wrapper
//      (#ifdef OMP_HAVE_FSI_TDPF).
//   4. Chrono::Sensor manager + Camera / DepthCamera / LiDAR / Radar / IMU /
//      GPS wrappers (#ifdef OMP_HAVE_SENSOR, render sensors guarded by
//      CHRONO_HAS_SENSOR_RENDER).
//   5. Chrono::FMI ChExternalFmu import wrapper (#ifdef OMP_HAVE_FMI).
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "chrono/assets/ChVisualMaterial.h"
#include "chrono/assets/ChVisualModel.h"
#include "chrono/utils/ChConstants.h"
#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChElementShellANCF_3443.h"
#include "chrono/fea/ChElementShellANCF_3833.h"
#include "chrono/fea/ChElementShellBST.h"
#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChMaterialShellANCF.h"
#include "chrono/fea/ChMaterialShellKirchhoff.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/fea/ChNodeFEAxyzDD.h"
#include "chrono/fea/ChNodeFEAxyzDDD.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/solver/ChSolverLumped.h"
#include "chrono/timestepper/ChTimestepperExplicit.h"

#ifdef OMP_HAVE_FSI_TDPF
#include "chrono_fsi/tdpf/ChFsiFluidSystemTDPF.h"
#include "chrono_fsi/tdpf/ChFsiSystemTDPF.h"
#include "chrono_fsi/tdpf/ChFsiTdpfTypes.h"
#endif

#ifdef OMP_HAVE_SENSOR
#include "chrono_sensor/ChConfigSensor.h"
#include "chrono_sensor/ChSensorManager.h"
#include "chrono_sensor/filters/ChFilterAccess.h"
#include "chrono_sensor/sensors/ChGPSSensor.h"
#include "chrono_sensor/sensors/ChIMUSensor.h"
#include "chrono_sensor/sensors/ChNoiseModel.h"
#include "chrono_sensor/sensors/ChSensorBuffer.h"
#ifdef CHRONO_HAS_SENSOR_RENDER
#include "chrono_sensor/filters/ChFilterPCfromDepth.h"
#include "chrono_sensor/filters/ChFilterRadarXYZReturn.h"
#include "chrono_sensor/sensors/ChCameraSensor.h"
#include "chrono_sensor/sensors/ChDepthCamera.h"
#include "chrono_sensor/sensors/ChLidarSensor.h"
#include "chrono_sensor/sensors/ChPhysCameraSensor.h"
#include "chrono_sensor/sensors/ChRadarSensor.h"
#endif
#endif

#ifdef OMP_HAVE_FMI
#include "chrono_fmi/ChConfigFMI.h"
#include "chrono_fmi/ChExternalFmu.h"
#endif

using namespace chrono;
using namespace chrono::fea;

namespace {

// Copy message safely into a C error buffer.
void put_err(char* buf, int len, const std::string& msg) {
    if (!buf || len <= 0)
        return;
    std::snprintf(buf, static_cast<size_t>(len), "%s", msg.c_str());
}

// Unit quaternion whose local Z axis aligns with unit vector `n` (matches omp_chrono.cpp).
ChQuaterniond quat_from_z(const ChVector3d& n_in) {
    ChVector3d z = n_in;
    if (z.Length2() < 1e-24)
        z = ChVector3d(0, 0, 1);
    else
        z.Normalize();
    ChVector3d ref = std::abs(z.z()) < 0.9 ? ChVector3d(0, 0, 1) : ChVector3d(1, 0, 0);
    ChVector3d x = Vcross(ref, z).GetNormalized();
    ChVector3d y = Vcross(z, x);
    ChMatrix33<> R;
    R.SetFromDirectionAxes(x, y, z);
    return R.GetQuaternion();
}

std::shared_ptr<ChMesh> get_mesh(OmpSys* s, int id) {
    if (id < 0 || id >= static_cast<int>(s->meshes.size()))
        throw std::out_of_range("invalid mesh id");
    return s->meshes[id];
}

// =============================================================================
// 1. Concrete J2 / von Mises plane-stress elastoplasticity for shell layers
// =============================================================================
//
// Governing equations (SI units: stress [Pa], strain [-], curvature [1/m],
// thickness z [m], force resultants [N/m], moment resultants [N*m/m]):
//
// Each layer spans z in [z_inf, z_sup] and is integrated through thickness with
// N_g = 5 Gauss-Legendre points z_g. At each point z_g, the local in-plane
// total strain in the ply material frame (rotated by fiber angle theta) is:
//
//   eps(z_g) = R_eps(theta) * (eps_m + z_g * kappa)    in Voigt {e11, e22, g12}
//
// where g12 = 2 * e12 is engineering shear strain.
//
// Constitutive model (plane-stress J2 von Mises plasticity with linear isotropic
// hardening, Simo & Taylor 1986 / de Souza Neto et al. Section 9.4.2):
//
//   C_ps = E / (1 - nu^2) * [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu)/2]]
//   P    = [[2/3, -1/3, 0], [-1/3, 2/3, 0], [0, 0, 2]]
//   xi   = sigma^T * P * sigma = (2/3) * (s11^2 - s11*s22 + s22^2 + 3*s12^2)
//   sigma_eq = sqrt(3/2 * xi)
//   Phi(sigma, eps_p_bar) = sigma_eq - (sigma_y + H * eps_p_bar) <= 0
//
// Implicit backward-Euler return mapping in principal-like plane-stress space:
//   sigma_{n+1} = A(dgamma) * sigma_trial,   A = (I + dgamma * C_ps * P)^{-1}
//   eps_p_bar_{n+1} = eps_p_bar_n + dgamma * sqrt((2/3) * xi(dgamma))
//   dgamma > 0 solved by Newton iteration on Phi(dgamma) = 0 to nr_yeld_tolerance.
//
// Integrated layer stress resultants:
//   N = sum_g w_g * sigma_{n+1}(z_g)          [N/m]
//   M = sum_g w_g * z_g * sigma_{n+1}(z_g)    [N*m/m]
// rotated back to the element frame by R_sig(-theta).
//
// Note: Upstream Chrono's ChElementShellReissner4 and ChElementShellBST do not
// yet allocate per-GP ChShell*InternalData arrays or pass mdata/mdata_new into
// ChMaterialShell*::ComputeStress (unlike ChElementBeamIGA). The classes below
// implement Chrono's ChPlasticityReissner / ChPlasticityKirchhoff interfaces
// directly so they activate automatically once upstream elements forward
// internal state, and can also be evaluated directly via
// omp_fe_shell_plasticity_eval.

constexpr int kShellPlasticGaussPts = 5;
// 5-point Gauss-Legendre abscissae and weights on [-1, 1]
constexpr double kGlXi[kShellPlasticGaussPts] = {
    -0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640};
constexpr double kGlW[kShellPlasticGaussPts] = {
    0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891};

struct PlaneStressPointState {
    double ep[3] = {0.0, 0.0, 0.0};  // plastic Voigt strain {ep11, ep22, gp12}
    double eq_p = 0.0;               // accumulated equivalent plastic strain
};

// Solve plane-stress J2 return mapping at one thickness point.
// Returns true if plastic yielding occurred.
bool plane_stress_j2_return(double E,
                            double nu,
                            double sigma_y,
                            double H,
                            double tol,
                            int max_iters,
                            const double eps_tot[3],
                            const PlaneStressPointState& st_old,
                            double sig_out[3],
                            PlaneStressPointState& st_new) {
    const double fac = E / (1.0 - nu * nu);
    const double G = E / (2.0 * (1.0 + nu));

    // Elastic trial strain and trial stress
    const double ee0 = eps_tot[0] - st_old.ep[0];
    const double ee1 = eps_tot[1] - st_old.ep[1];
    const double ee2 = eps_tot[2] - st_old.ep[2];

    const double s_tr[3] = {fac * (ee0 + nu * ee1), fac * (nu * ee0 + ee1), G * ee2};

    const double xi_tr =
        (2.0 / 3.0) * (s_tr[0] * s_tr[0] - s_tr[0] * s_tr[1] + s_tr[1] * s_tr[1] + 3.0 * s_tr[2] * s_tr[2]);
    const double seq_tr = std::sqrt(std::max(0.0, 1.5 * xi_tr));
    const double yield_old = sigma_y + H * st_old.eq_p;

    if (seq_tr <= yield_old || sigma_y <= 0.0) {
        sig_out[0] = s_tr[0];
        sig_out[1] = s_tr[1];
        sig_out[2] = s_tr[2];
        st_new = st_old;
        return false;
    }

    // Diagonalized plane-stress representation (de Souza Neto et al. Section 9.4.2):
    //   s_plus  = (s11 + s22)/2   eigenvalue of C_ps*P is a1 = E / (3*(1 - nu))
    //   s_minus = (s11 - s22)/2   eigenvalue of C_ps*P is a2 = 2*G = E / (1 + nu)
    //   s12                       eigenvalue of C_ps*P is a2 = 2*G
    // Under return mapping with multiplier dg:
    //   s_plus(dg)  = s_plus_tr  / (1 + dg * a1)
    //   s_minus(dg) = s_minus_tr / (1 + dg * a2)
    //   s12(dg)     = s12_tr     / (1 + dg * a2)
    //   xi(dg)      = (2/3) * s_plus(dg)^2 + 2 * (s_minus(dg)^2 + s12(dg)^2)
    //   sigma_eq(dg)= sqrt(1.5 * xi(dg))
    //   eq_p(dg)    = eq_p_old + dg * sqrt((2/3) * xi(dg))
    const double a1 = E / (3.0 * (1.0 - nu));
    const double a2 = 2.0 * G;
    const double sp_tr = 0.5 * (s_tr[0] + s_tr[1]);
    const double sm_tr = 0.5 * (s_tr[0] - s_tr[1]);
    const double s12_tr = s_tr[2];
    const double sm2_tr = sm_tr * sm_tr + s12_tr * s12_tr;

    double dg = 0.0;
    const int niter = std::max(max_iters, 20);
    const double ftol = std::max(tol, 1e-12) * std::max(sigma_y, 1.0);
    for (int it = 0; it < niter; ++it) {
        const double d1 = 1.0 + dg * a1;
        const double d2 = 1.0 + dg * a2;
        const double t1 = (sp_tr * sp_tr) / (d1 * d1);
        const double t2 = sm2_tr / (d2 * d2);
        const double xi = (2.0 / 3.0) * t1 + 2.0 * t2;
        const double dxi = -(4.0 / 3.0) * a1 * t1 / d1 - 4.0 * a2 * t2 / d2;

        const double s_eq = std::sqrt(std::max(1e-30, 1.5 * xi));
        const double ds_eq = 0.75 * dxi / s_eq;

        const double dep = dg * std::sqrt(std::max(1e-30, (2.0 / 3.0) * xi));
        const double ddep = std::sqrt(std::max(1e-30, (2.0 / 3.0) * xi)) +
                            dg * (1.0 / 3.0) * dxi / std::sqrt(std::max(1e-30, (2.0 / 3.0) * xi));

        const double phi = s_eq - (sigma_y + H * (st_old.eq_p + dep));
        if (std::abs(phi) <= ftol)
            break;

        const double dphi = ds_eq - H * ddep;
        if (std::abs(dphi) < 1e-30)
            break;
        dg -= phi / dphi;
        if (dg < 0.0)
            dg = 0.0;
    }

    const double sp = sp_tr / (1.0 + dg * a1);
    const double sm = sm_tr / (1.0 + dg * a2);
    const double s12 = s12_tr / (1.0 + dg * a2);

    sig_out[0] = sp + sm;
    sig_out[1] = sp - sm;
    sig_out[2] = s12;

    // Plastic strain increment: dep = dg * P * sig_out
    const double p0 = (2.0 / 3.0) * sig_out[0] - (1.0 / 3.0) * sig_out[1];
    const double p1 = -(1.0 / 3.0) * sig_out[0] + (2.0 / 3.0) * sig_out[1];
    const double p2 = 2.0 * sig_out[2];

    st_new.ep[0] = st_old.ep[0] + dg * p0;
    st_new.ep[1] = st_old.ep[1] + dg * p1;
    st_new.ep[2] = st_old.ep[2] + dg * p2;

    const double xi_f = (2.0 / 3.0) * (sig_out[0] * sig_out[0] - sig_out[0] * sig_out[1] +
                                       sig_out[1] * sig_out[1] + 3.0 * sig_out[2] * sig_out[2]);
    st_new.eq_p = st_old.eq_p + dg * std::sqrt(std::max(0.0, (2.0 / 3.0) * xi_f));
    return true;
}

// Rotate Voigt strain {e11, e22, g12} by angle theta (element -> ply axes).
void rot_strain(const double e_in[3], double theta, double e_out[3]) {
    if (std::abs(theta) < 1e-15) {
        e_out[0] = e_in[0];
        e_out[1] = e_in[1];
        e_out[2] = e_in[2];
        return;
    }
    const double c = std::cos(theta), s = std::sin(theta);
    const double c2 = c * c, s2 = s * s, cs = c * s;
    e_out[0] = c2 * e_in[0] + s2 * e_in[1] + cs * e_in[2];
    e_out[1] = s2 * e_in[0] + c2 * e_in[1] - cs * e_in[2];
    e_out[2] = -2.0 * cs * e_in[0] + 2.0 * cs * e_in[1] + (c2 - s2) * e_in[2];
}

// Rotate Voigt stress {s11, s22, s12} by -theta (ply -> element axes).
void rot_stress_back(const double s_in[3], double theta, double s_out[3]) {
    if (std::abs(theta) < 1e-15) {
        s_out[0] = s_in[0];
        s_out[1] = s_in[1];
        s_out[2] = s_in[2];
        return;
    }
    const double c = std::cos(theta), s = std::sin(theta);
    const double c2 = c * c, s2 = s * s, cs = c * s;
    s_out[0] = c2 * s_in[0] + s2 * s_in[1] - 2.0 * cs * s_in[2];
    s_out[1] = s2 * s_in[0] + c2 * s_in[1] + 2.0 * cs * s_in[2];
    s_out[2] = cs * s_in[0] - cs * s_in[1] + (c2 - s2) * s_in[2];
}

class OmpShellReissnerPlasticData : public ChShellReissnerInternalData {
  public:
    std::array<PlaneStressPointState, kShellPlasticGaussPts> pts;

    void Copy(const ChShellReissnerInternalData& other) override {
        ChShellReissnerInternalData::Copy(other);
        if (auto* p = dynamic_cast<const OmpShellReissnerPlasticData*>(&other)) {
            pts = p->pts;
        }
    }
};

class OmpPlasticityReissnerJ2 : public ChPlasticityReissner {
  public:
    OmpPlasticityReissnerJ2(double E, double nu, double sigma_y, double H, double alpha = 1.0, double beta = 0.01)
        : m_E(E), m_nu(nu), m_sigma_y(sigma_y), m_H(H), m_alpha(alpha), m_beta(beta) {
        nr_yeld_tolerance = 1e-9;
        nr_yeld_maxiters = 25;
    }

    bool ComputeStressWithReturnMapping(ChVector3d& n_u,
                                        ChVector3d& n_v,
                                        ChVector3d& m_u,
                                        ChVector3d& m_v,
                                        ChShellReissnerInternalData& data_new,
                                        const ChVector3d& eps_u_trial,
                                        const ChVector3d& eps_v_trial,
                                        const ChVector3d& kur_u_trial,
                                        const ChVector3d& kur_v_trial,
                                        const ChShellReissnerInternalData& data,
                                        const double z_inf,
                                        const double z_sup,
                                        const double angle) override {
        const double h = z_sup - z_inf;
        const double z_mid = 0.5 * (z_inf + z_sup);
        const double half_h = 0.5 * h;
        const double G = m_E / (2.0 * (1.0 + m_nu));

        // Map 6-field Reissner strains to symmetric in-plane membrane/bending Voigt vectors.
        // In Witkowski / Chrono Reissner convention:
        //   eps_u = (e_11, e_12, gamma_13), eps_v = (e_21, e_22, gamma_23)
        //   kur_u = (k_11, k_12, k_13),     kur_v = (k_21, k_22, k_23)
        // Note bending curvature sign in ChElasticityReissnerIsothropic:
        //   e_11(z) = eps_u.x - z * kur_u.y,  e_22(z) = eps_v.y + z * kur_v.x
        //   g_12(z) = (eps_u.y + eps_v.x) + z * (kur_u.x - kur_v.y)
        const double em_el[3] = {eps_u_trial.x(), eps_v_trial.y(), eps_u_trial.y() + eps_v_trial.x()};
        const double km_el[3] = {-kur_u_trial.y(), kur_v_trial.x(), kur_u_trial.x() - kur_v_trial.y()};

        double em_ply[3], km_ply[3];
        rot_strain(em_el, angle, em_ply);
        rot_strain(km_el, angle, km_ply);

        const auto* d_old = dynamic_cast<const OmpShellReissnerPlasticData*>(&data);
        auto* d_new = dynamic_cast<OmpShellReissnerPlasticData*>(&data_new);

        double N_ply[3] = {0.0, 0.0, 0.0};
        double M_ply[3] = {0.0, 0.0, 0.0};
        bool yielded = false;
        double eq_p_avg = 0.0;

        for (int g = 0; g < kShellPlasticGaussPts; ++g) {
            const double z = z_mid + half_h * kGlXi[g];
            const double w = half_h * kGlW[g];
            const double eps_z[3] = {em_ply[0] + z * km_ply[0], em_ply[1] + z * km_ply[1], em_ply[2] + z * km_ply[2]};

            PlaneStressPointState st_in;
            if (d_old)
                st_in = d_old->pts[g];
            PlaneStressPointState st_out;
            double sig[3];
            if (plane_stress_j2_return(m_E, m_nu, m_sigma_y, m_H, nr_yeld_tolerance, nr_yeld_maxiters, eps_z, st_in,
                                       sig, st_out)) {
                yielded = true;
            }
            if (d_new)
                d_new->pts[g] = st_out;
            eq_p_avg += 0.5 * kGlW[g] * st_out.eq_p;

            for (int c = 0; c < 3; ++c) {
                N_ply[c] += w * sig[c];
                M_ply[c] += w * z * sig[c];
            }
        }
        data_new.p_strain_acc = eq_p_avg;

        double N_el[3], M_el[3];
        rot_stress_back(N_ply, angle, N_el);
        rot_stress_back(M_ply, angle, M_el);

        // Elastic transverse shear & drilling stiffness terms (consistent with ChElasticityReissnerIsothropic)
        const double z3 = (z_sup * z_sup * z_sup - z_inf * z_inf * z_inf) / 3.0;
        const double asym_shear = m_beta * G * h * (eps_u_trial.y() - eps_v_trial.x());
        const double n13 = m_alpha * G * h * eps_u_trial.z();
        const double n23 = m_alpha * G * h * eps_v_trial.z();
        const double m13 = m_beta * G * z3 * kur_u_trial.z();
        const double m23 = m_beta * G * z3 * kur_v_trial.z();

        n_u = ChVector3d(N_el[0], N_el[2] + asym_shear, n13);
        n_v = ChVector3d(N_el[2] - asym_shear, N_el[1], n23);
        m_u = ChVector3d(M_el[2], -M_el[0], m13);
        m_v = ChVector3d(M_el[1], -M_el[2], m23);
        return yielded;
    }

    void CreatePlasticityData(int numpoints,
                              std::vector<std::unique_ptr<ChShellReissnerInternalData>>& plastic_data) override {
        plastic_data.clear();
        plastic_data.reserve(numpoints);
        for (int i = 0; i < numpoints; ++i)
            plastic_data.push_back(std::make_unique<OmpShellReissnerPlasticData>());
    }

  private:
    double m_E, m_nu, m_sigma_y, m_H, m_alpha, m_beta;
};

class OmpShellKirchhoffPlasticData : public ChShellKirchhoffInternalData {
  public:
    std::array<PlaneStressPointState, kShellPlasticGaussPts> pts;

    void Copy(const ChShellKirchhoffInternalData& other) override {
        ChShellKirchhoffInternalData::Copy(other);
        if (auto* p = dynamic_cast<const OmpShellKirchhoffPlasticData*>(&other)) {
            pts = p->pts;
        }
    }
};

class OmpPlasticityKirchhoffJ2 : public ChPlasticityKirchhoff {
  public:
    OmpPlasticityKirchhoffJ2(double E, double nu, double sigma_y, double H)
        : m_E(E), m_nu(nu), m_sigma_y(sigma_y), m_H(H) {
        nr_yeld_tolerance = 1e-9;
        nr_yeld_maxiters = 25;
    }

    bool ComputeStressWithReturnMapping(ChVector3d& n,
                                        ChVector3d& m,
                                        ChShellKirchhoffInternalData& data_new,
                                        const ChVector3d& eps_trial,
                                        const ChVector3d& kur_trial,
                                        const ChShellKirchhoffInternalData& data,
                                        const double z_inf,
                                        const double z_sup,
                                        const double angle) override {
        const double h = z_sup - z_inf;
        const double z_mid = 0.5 * (z_inf + z_sup);
        const double half_h = 0.5 * h;

        const double em_el[3] = {eps_trial.x(), eps_trial.y(), eps_trial.z()};
        const double km_el[3] = {kur_trial.x(), kur_trial.y(), kur_trial.z()};

        double em_ply[3], km_ply[3];
        rot_strain(em_el, angle, em_ply);
        rot_strain(km_el, angle, km_ply);

        const auto* d_old = dynamic_cast<const OmpShellKirchhoffPlasticData*>(&data);
        auto* d_new = dynamic_cast<OmpShellKirchhoffPlasticData*>(&data_new);

        double N_ply[3] = {0.0, 0.0, 0.0};
        double M_ply[3] = {0.0, 0.0, 0.0};
        bool yielded = false;
        double eq_p_avg = 0.0;

        for (int g = 0; g < kShellPlasticGaussPts; ++g) {
            const double z = z_mid + half_h * kGlXi[g];
            const double w = half_h * kGlW[g];
            const double eps_z[3] = {em_ply[0] + z * km_ply[0], em_ply[1] + z * km_ply[1], em_ply[2] + z * km_ply[2]};

            PlaneStressPointState st_in;
            if (d_old)
                st_in = d_old->pts[g];
            PlaneStressPointState st_out;
            double sig[3];
            if (plane_stress_j2_return(m_E, m_nu, m_sigma_y, m_H, nr_yeld_tolerance, nr_yeld_maxiters, eps_z, st_in,
                                       sig, st_out)) {
                yielded = true;
            }
            if (d_new)
                d_new->pts[g] = st_out;
            eq_p_avg += 0.5 * kGlW[g] * st_out.eq_p;

            for (int c = 0; c < 3; ++c) {
                N_ply[c] += w * sig[c];
                M_ply[c] += w * z * sig[c];
            }
        }
        data_new.p_strain_acc = eq_p_avg;

        double N_el[3], M_el[3];
        rot_stress_back(N_ply, angle, N_el);
        rot_stress_back(M_ply, angle, M_el);

        n = ChVector3d(N_el[0], N_el[1], N_el[2]);
        m = ChVector3d(M_el[0], M_el[1], M_el[2]);
        return yielded;
    }

    void CreatePlasticityData(int numpoints,
                              std::vector<std::unique_ptr<ChShellKirchhoffInternalData>>& plastic_data) override {
        plastic_data.clear();
        plastic_data.reserve(numpoints);
        for (int i = 0; i < numpoints; ++i)
            plastic_data.push_back(std::make_unique<OmpShellKirchhoffPlasticData>());
    }

  private:
    double m_E, m_nu, m_sigma_y, m_H;
};

}  // namespace

// =============================================================================
// Opaque state definitions for TDPF and Sensor (forward-declared in omp_internal.h)
// =============================================================================

namespace omp {

struct TdpfState {
#ifdef OMP_HAVE_FSI_TDPF
    std::unique_ptr<chrono::fsi::tdpf::ChFsiFluidSystemTDPF> fluid;
    std::unique_ptr<chrono::fsi::tdpf::ChFsiSystemTDPF> fsi;
    std::vector<ChVector3d> ref_points;
    bool has_custom_ref_points = false;
    bool initialized = false;
    int num_bodies = 0;
#endif
};

struct SensorState {
#ifdef OMP_HAVE_SENSOR
    enum class Kind { Camera, DepthCamera, Lidar, Radar, Accel, Gyro, Magnet, Gps };
    struct Entry {
        Kind kind;
        std::shared_ptr<chrono::sensor::ChSensor> sensor;
    };
    std::shared_ptr<chrono::sensor::ChSensorManager> mgr;
    std::vector<Entry> sensors;
#endif
};

}  // namespace omp

// =============================================================================
// FMI handle registry (supports attached-to-OmpSys or standalone FMU stepping)
// =============================================================================

#ifdef OMP_HAVE_FMI
namespace {
struct FmiEntry {
    std::shared_ptr<ChExternalFmu> fmu;
    std::unique_ptr<ChSystemSMC> own_sys;  // non-null when created standalone (s == nullptr)
    OmpSys* parent_sys = nullptr;          // non-null when attached to an OmpSys
    bool initialized = false;
};

std::mutex g_fmi_mu;
std::vector<std::unique_ptr<FmiEntry>> g_fmus;

FmiEntry* get_fmi(int handle) {
    std::lock_guard<std::mutex> lk(g_fmi_mu);
    if (handle < 0 || static_cast<size_t>(handle) >= g_fmus.size())
        return nullptr;
    return g_fmus[static_cast<size_t>(handle)].get();
}
}  // namespace
#endif

// =============================================================================
// C API Exports
// =============================================================================

extern "C" {

// -----------------------------------------------------------------------------
// 1. Multi-ply composite laminate shells & elastoplastic shell materials
// -----------------------------------------------------------------------------

int omp_fe_shell_laminate_add(OmpSys* s,
                              int mesh,
                              int code,
                              const double* xyz,
                              int nnodes,
                              const double* dirs,
                              const int* boundary,
                              const int* conn,
                              int nelem,
                              int npe,
                              const double* plies,
                              int nplies,
                              int stride,
                              int z_ref_mode,
                              double z_ref_val,
                              int* first_node,
                              int* part_id) {
    OMP_TRY
    if (code < 20 || code > 24)
        throw std::invalid_argument("omp_fe_shell_laminate_add: code must be 20..24 (shell element)");
    if (!plies || nplies <= 0 || stride < 13)
        throw std::invalid_argument("omp_fe_shell_laminate_add: requires nplies >= 1 and stride >= 13");
    if (!xyz || nnodes <= 0 || !conn || nelem <= 0)
        throw std::invalid_argument("omp_fe_shell_laminate_add: invalid node/element arrays");

    auto m = get_mesh(s, mesh);
    int mi = s->mesh_modal[mesh];
    std::shared_ptr<ChMesh> bmesh = mi >= 0 ? s->modal[mi].boundary : m;

    auto P = [&](int i) { return ChVector3d(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]); };
    auto D = [&](int i) {
        return dirs ? ChVector3d(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]) : ChVector3d(0, 0, 1);
    };
    auto C = [&](int e, int k) { return conn[e * npe + k]; };
    auto ply_val = [&](int p, int j, double def = 0.0) {
        return j < stride ? plies[static_cast<size_t>(p) * stride + j] : def;
    };

    if (first_node)
        *first_node = static_cast<int>(s->nodes.size());

    omp::FePart part;
    part.code = code;
    part.mesh = m;

    // Create shell nodes matching element code (identical to omp_fe_part_add)
    std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
    for (int i = 0; i < nnodes; ++i) {
        ChVector3d n = D(i);
        switch (code) {
            case 20: {
                auto r = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(P(i), quat_from_z(n)));
                r->GetInertia().setZero();
                r->SetMass(0);
                nd[i] = r;
                break;
            }
            case 21:
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzD>(P(i), n.GetNormalized());
                break;
            case 22: {
                ChMatrix33<> R(quat_from_z(n));
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), R.GetAxisX(), R.GetAxisY(), R.GetAxisZ());
                break;
            }
            case 23:
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzDD>(P(i), n.GetNormalized(), VNULL);
                break;
            default:  // 24: BST
                nd[i] = chrono_types::make_shared<ChNodeFEAxyz>(P(i));
                break;
        }
        if (boundary && boundary[i])
            bmesh->AddNode(nd[i]);
        else
            m->AddNode(nd[i]);
        s->AddNode(nd[i], code == 20 ? omp::NodeKind::XyzRot : omp::NodeKind::Xyz);
    }

    // Build per-ply material objects
    // Ply layout: [0:t, 1:ortho, 2:E, 3:nu, 4:Ex, 5:Ey, 6:nuxy, 7:Gxy, 8:Gxz, 9:Gyz,
    //              10:rho, 11:damp, 12:theta_deg, 13:yield_stress, 14:hardening_H]
    struct PlySpec {
        double t;
        double theta;
        double damp;
        std::shared_ptr<ChMaterialShellReissner> rmat;
        std::shared_ptr<ChMaterialShellANCF> amat;
        std::shared_ptr<ChMaterialShellKirchhoff> kmat;
    };
    std::vector<PlySpec> specs(static_cast<size_t>(nplies));
    double max_damp = 0.0;
    for (int p = 0; p < nplies; ++p) {
        const double t = ply_val(p, 0);
        if (t <= 0.0)
            throw std::invalid_argument("omp_fe_shell_laminate_add: ply thickness must be > 0");
        const bool ortho = ply_val(p, 1) > 0.5;
        const double E = ply_val(p, 2, 2e11);
        const double nu = ply_val(p, 3, 0.3);
        const double Ex = ply_val(p, 4, E);
        const double Ey = ply_val(p, 5, E);
        const double nuxy = ply_val(p, 6, nu);
        const double Gxy = ply_val(p, 7, E / (2.0 * (1.0 + nu)));
        const double Gxz = ply_val(p, 8, Gxy);
        const double Gyz = ply_val(p, 9, Gxy);
        const double rho = ply_val(p, 10, 7800.0);
        const double damp = ply_val(p, 11, 0.0);
        const double theta = ply_val(p, 12, 0.0) * CH_DEG_TO_RAD;
        const double yield_s = ply_val(p, 13, 0.0);
        const double hard_H = ply_val(p, 14, 0.0);
        max_damp = std::max(max_damp, damp);

        PlySpec ps;
        ps.t = t;
        ps.theta = theta;
        ps.damp = damp;

        if (code == 20) {
            std::shared_ptr<ChElasticityReissner> el;
            if (ortho)
                el = chrono_types::make_shared<ChElasticityReissnerOrthotropic>(Ex, Ey, nuxy, Gxy, Gxz, Gyz);
            else
                el = chrono_types::make_shared<ChElasticityReissnerIsothropic>(E, nu, 1.0, 0.01);
            ps.rmat = chrono_types::make_shared<ChMaterialShellReissner>(el);
            ps.rmat->SetDensity(rho);
            if (damp > 0.0)
                ps.rmat->SetDamping(chrono_types::make_shared<ChDampingReissnerRayleigh>(el, damp));
            if (yield_s > 0.0) {
                double E_pl = ortho ? Ex : E;
                double nu_pl = ortho ? nuxy : nu;
                ps.rmat->SetPlasticity(
                    chrono_types::make_shared<OmpPlasticityReissnerJ2>(E_pl, nu_pl, yield_s, hard_H, 1.0, 0.01));
            }
        } else if (code == 24) {
            std::shared_ptr<ChElasticityKirchhoff> el;
            if (ortho)
                el = chrono_types::make_shared<ChElasticityKirchhoffOrthotropic>(Ex, Ey, nuxy, Gxy);
            else
                el = chrono_types::make_shared<ChElasticityKirchhoffIsothropic>(E, nu);
            ps.kmat = chrono_types::make_shared<ChMaterialShellKirchhoff>(el);
            ps.kmat->SetDensity(rho);
            if (damp > 0.0)
                ps.kmat->SetDamping(chrono_types::make_shared<ChDampingKirchhoffRayleigh>(el, damp));
            if (yield_s > 0.0) {
                double E_pl = ortho ? Ex : E;
                double nu_pl = ortho ? nuxy : nu;
                ps.kmat->SetPlasticity(
                    chrono_types::make_shared<OmpPlasticityKirchhoffJ2>(E_pl, nu_pl, yield_s, hard_H));
            }
        } else {
            if (ortho) {
                ps.amat = chrono_types::make_shared<ChMaterialShellANCF>(
                    rho, ChVector3d(Ex, Ey, Ey), ChVector3d(nuxy, nuxy, nuxy), ChVector3d(Gxy, Gxz, Gyz));
            } else {
                ps.amat = chrono_types::make_shared<ChMaterialShellANCF>(rho, E, nu);
            }
        }
        specs[static_cast<size_t>(p)] = std::move(ps);
    }

    // Create shell elements and stack all layers
    for (int e = 0; e < nelem; ++e) {
        std::shared_ptr<ChElementBase> el;
        auto q = [&](int k) { return nd[C(e, k)]; };
        double dx = 0.0, dy = 0.0;
        if (code >= 21 && code <= 23) {
            dx = 0.5 * ((P(C(e, 1)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 3 % npe))).Length());
            dy = npe >= 4 ? 0.5 * ((P(C(e, 3)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 1))).Length()) : dx;
        }
        switch (code) {
            case 20: {
                auto x = chrono_types::make_shared<ChElementShellReissner4>();
                x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzrot>(q(0)),
                            std::static_pointer_cast<ChNodeFEAxyzrot>(q(1)),
                            std::static_pointer_cast<ChNodeFEAxyzrot>(q(2)),
                            std::static_pointer_cast<ChNodeFEAxyzrot>(q(3)));
                for (const auto& ps : specs)
                    x->AddLayer(ps.t, ps.theta, ps.rmat);
                if (z_ref_mode == 1)
                    x->SetLayerZreference(z_ref_val);
                else
                    x->SetLayerZreferenceCentered();
                el = x;
                break;
            }
            case 21: {
                auto x = chrono_types::make_shared<ChElementShellANCF_3423>();
                x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzD>(q(0)),
                            std::static_pointer_cast<ChNodeFEAxyzD>(q(1)),
                            std::static_pointer_cast<ChNodeFEAxyzD>(q(2)),
                            std::static_pointer_cast<ChNodeFEAxyzD>(q(3)));
                x->SetDimensions(dx, dy);
                for (const auto& ps : specs)
                    x->AddLayer(ps.t, ps.theta, ps.amat);
                x->SetAlphaDamp(max_damp);
                el = x;
                break;
            }
            case 22: {
                auto x = chrono_types::make_shared<ChElementShellANCF_3443>();
                x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDDD>(q(0)),
                            std::static_pointer_cast<ChNodeFEAxyzDDD>(q(1)),
                            std::static_pointer_cast<ChNodeFEAxyzDDD>(q(2)),
                            std::static_pointer_cast<ChNodeFEAxyzDDD>(q(3)));
                x->SetDimensions(dx, dy);
                for (const auto& ps : specs)
                    x->AddLayer(ps.t, ps.theta, ps.amat);
                x->SetAlphaDamp(max_damp);
                el = x;
                break;
            }
            case 23: {
                auto x = chrono_types::make_shared<ChElementShellANCF_3833>();
                auto g = [&](int k) { return std::static_pointer_cast<ChNodeFEAxyzDD>(q(k)); };
                x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                x->SetDimensions(dx, dy);
                for (const auto& ps : specs)
                    x->AddLayer(ps.t, ps.theta, ps.amat);
                x->SetAlphaDamp(max_damp);
                el = x;
                break;
            }
            case 24: {
                auto x = chrono_types::make_shared<ChElementShellBST>();
                auto g = [&](int k) -> std::shared_ptr<ChNodeFEAxyz> {
                    int idx = C(e, k);
                    return idx < 0 ? nullptr : std::static_pointer_cast<ChNodeFEAxyz>(nd[idx]);
                };
                x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5));
                for (const auto& ps : specs)
                    x->AddLayer(ps.t, ps.theta, ps.kmat);
                if (z_ref_mode == 1)
                    x->SetLayerZreference(z_ref_val);
                else
                    x->SetLayerZreferenceCentered();
                el = x;
                break;
            }
        }
        m->AddElement(el);
        part.elems.push_back(el);
    }

    if (part_id)
        *part_id = static_cast<int>(s->parts.size());
    s->parts.push_back(std::move(part));
    return nnodes;
    OMP_CATCH(-1)
}

int omp_fe_shell_num_layers(OmpSys* s, int part) {
    if (!s)
        return -1;
    return omp_guarded(s, -1, [&]() -> int {
        if (part < 0 || part >= static_cast<int>(s->parts.size()))
            return -1;
        const auto& p = s->parts[part];
        if (p.elems.empty())
            return 0;
        const auto& el = p.elems[0];
        if (auto x = std::dynamic_pointer_cast<ChElementShellReissner4>(el))
            return static_cast<int>(x->GetNumLayers());
        if (auto x = std::dynamic_pointer_cast<ChElementShellANCF_3423>(el))
            return static_cast<int>(x->GetNumLayers());
        if (auto x = std::dynamic_pointer_cast<ChElementShellANCF_3443>(el))
            return static_cast<int>(x->GetNumLayers());
        if (auto x = std::dynamic_pointer_cast<ChElementShellANCF_3833>(el))
            return static_cast<int>(x->GetNumLayers());
        if (auto x = std::dynamic_pointer_cast<ChElementShellBST>(el))
            return static_cast<int>(x->GetNumLayers());
        return 0;
    });
}

int omp_fe_shell_plasticity_eval(int kind,
                                 double E,
                                 double nu,
                                 double sigma_y,
                                 double H,
                                 double thickness,
                                 double theta_deg,
                                 const double strain[6],
                                 double out_stress[6],
                                 double* out_eq_pstrain) {
    if (!strain || !out_stress || thickness <= 0.0 || E <= 0.0)
        return -1;
    const double z_inf = -0.5 * thickness;
    const double z_sup = 0.5 * thickness;
    const double angle = theta_deg * CH_DEG_TO_RAD;
    try {
        if (kind == 1) {
            auto pl = chrono_types::make_shared<OmpPlasticityReissnerJ2>(E, nu, sigma_y, H, 1.0, 0.01);
            OmpShellReissnerPlasticData d_old, d_new;
            ChVector3d n_u, n_v, m_u, m_v;
            // strain = [e11, e22, g12, k11, k22, k12]
            ChVector3d eps_u(strain[0], 0.5 * strain[2], 0.0);
            ChVector3d eps_v(0.5 * strain[2], strain[1], 0.0);
            ChVector3d kur_u(0.5 * strain[5], -strain[3], 0.0);
            ChVector3d kur_v(strain[4], -0.5 * strain[5], 0.0);
            bool yld = pl->ComputeStressWithReturnMapping(n_u, n_v, m_u, m_v, d_new, eps_u, eps_v, kur_u, kur_v, d_old,
                                                          z_inf, z_sup, angle);
            out_stress[0] = n_u.x();
            out_stress[1] = n_v.y();
            out_stress[2] = 0.5 * (n_u.y() + n_v.x());
            out_stress[3] = -m_u.y();
            out_stress[4] = m_v.x();
            out_stress[5] = 0.5 * (m_u.x() - m_v.y());
            if (out_eq_pstrain)
                *out_eq_pstrain = d_new.p_strain_acc;
            return yld ? 1 : 0;
        } else {
            auto pl = chrono_types::make_shared<OmpPlasticityKirchhoffJ2>(E, nu, sigma_y, H);
            OmpShellKirchhoffPlasticData d_old, d_new;
            ChVector3d n, m;
            ChVector3d eps(strain[0], strain[1], strain[2]);
            ChVector3d kur(strain[3], strain[4], strain[5]);
            bool yld =
                pl->ComputeStressWithReturnMapping(n, m, d_new, eps, kur, d_old, z_inf, z_sup, angle);
            out_stress[0] = n.x();
            out_stress[1] = n.y();
            out_stress[2] = n.z();
            out_stress[3] = m.x();
            out_stress[4] = m.y();
            out_stress[5] = m.z();
            if (out_eq_pstrain)
                *out_eq_pstrain = d_new.p_strain_acc;
            return yld ? 1 : 0;
        }
    } catch (...) {
        return -1;
    }
}

// -----------------------------------------------------------------------------
// 2. Explicit timesteppers (dispatch codes 4, 5, 6)
// -----------------------------------------------------------------------------

int omp_set_explicit_integrator(OmpSys* s, int type, int diagonal_lumping, double ck, double cr) {
    if (!s)
        return -1;
    OMP_TRY
    if (s->multicore) {
        s->err = "explicit timestepper selection is not supported on ChSystemMulticore";
        return -1;
    }
    switch (type) {
        case 4:
            s->sys.SetTimestepperType(ChTimestepper::Type::LEAPFROG);
            break;
        case 5:
            s->sys.SetTimestepperType(ChTimestepper::Type::EULER_EXPLICIT_II);
            break;
        case 6:
            // ChSystem::SetTimestepperType does not include EULER_SEMI_IMPLICIT in its switch;
            // instantiate and install ChTimestepperEulerSemiImplicit directly via SetTimestepper().
            s->sys.SetTimestepper(chrono_types::make_shared<ChTimestepperEulerSemiImplicit>(&s->sys));
            break;
        default:
            s->err = "omp_set_explicit_integrator: unknown code (expected 4=Leapfrog, 5=EulerExplicitII, 6=EulerSemiImplicit)";
            return -1;
    }
    if (auto te = std::dynamic_pointer_cast<ChTimestepperExplicit>(s->sys.GetTimestepper())) {
        if (diagonal_lumping) {
            te->SetConstraintsAsPenaltyON(ck > 0.0 ? ck : 1000.0, cr >= 0.0 ? cr : 0.0);
            s->sys.SetSolver(chrono_types::make_shared<ChSolverLumped>());
        } else {
            te->SetConstraintsAsPenaltyOFF();
        }
    }
    return 0;
    OMP_CATCH(-1)
}

// -----------------------------------------------------------------------------
// 3. HydroChrono ChFsiSystemTDPF time-domain potential-flow FSI
// -----------------------------------------------------------------------------

#ifdef OMP_HAVE_FSI_TDPF

int omp_tdpf_available(void) { return 1; }

int omp_tdpf_create(OmpSys* s, const char* hydro_h5_file, double step_size) {
    if (!s)
        return -1;
    OMP_TRY
    if (!hydro_h5_file || !*hydro_h5_file)
        throw std::invalid_argument("omp_tdpf_create: hydro_h5_file path is required");
    if (step_size <= 0.0)
        throw std::invalid_argument("omp_tdpf_create: step_size must be > 0");
    // The file is only read by ChFsiSystemTDPF::Initialize; a missing or unreadable one would abort there
    // (ChAssertAlways / HDF5 error), so refuse it here.
    {
        std::error_code ec;
        const std::filesystem::path path(hydro_h5_file);
        if (!std::filesystem::is_regular_file(path, ec) || !std::ifstream(path, std::ios::binary))
            throw std::invalid_argument(std::string("omp_tdpf_create: hydro data file '") + hydro_h5_file +
                                        "' does not exist or cannot be read");
    }

    auto st = std::make_shared<omp::TdpfState>();
    st->fluid = std::make_unique<chrono::fsi::tdpf::ChFsiFluidSystemTDPF>();
    st->fluid->SetHydroFilename(hydro_h5_file);
    st->fsi = std::make_unique<chrono::fsi::tdpf::ChFsiSystemTDPF>(&s->sys, st->fluid.get());
    st->fsi->SetGravitationalAcceleration(s->sys.GetGravitationalAcceleration());
    st->fsi->SetVerbose(false);
    st->fsi->SetStepSizeCFD(step_size);
    st->fsi->SetStepsizeMBD(step_size);
    s->tdpf = std::move(st);
    return 0;
    OMP_CATCH(-1)
}

int omp_tdpf_add_body(OmpSys* s, int body_id, const char* hydro_body_name, const double ref_pt[3]) {
    if (!s || !s->tdpf || !s->tdpf->fsi) {
        if (s)
            s->err = "omp_tdpf_add_body: call omp_tdpf_create first";
        return -1;
    }
    OMP_TRY
    if (s->tdpf->initialized)
        throw std::runtime_error("omp_tdpf_add_body: cannot add bodies after omp_tdpf_initialize");
    auto body = s->Body(body_id);
    if (hydro_body_name && *hydro_body_name)
        body->SetName(hydro_body_name);
    s->tdpf->fsi->AddRigidBody(body, nullptr, false);
    if (ref_pt) {
        s->tdpf->ref_points.emplace_back(ref_pt[0], ref_pt[1], ref_pt[2]);
        s->tdpf->has_custom_ref_points = true;
    } else {
        s->tdpf->ref_points.emplace_back(0.0, 0.0, 0.0);
    }
    return s->tdpf->num_bodies++;
    OMP_CATCH(-1)
}

int omp_tdpf_set_waves(OmpSys* s,
                       int wave_type,
                       double amp_or_hs,
                       double period_or_tp,
                       double dir_deg,
                       double gamma,
                       double depth,
                       double ramp_s,
                       int n_omega,
                       int seed) {
    if (!s || !s->tdpf || !s->tdpf->fluid) {
        if (s)
            s->err = "omp_tdpf_set_waves: call omp_tdpf_create first";
        return -1;
    }
    OMP_TRY
    if (s->tdpf->initialized)
        throw std::runtime_error("omp_tdpf_set_waves: cannot change sea state after omp_tdpf_initialize");

    chrono::fsi::tdpf::ChTdpfSeaState sea;
    sea.depth = depth > 0.0 ? depth : 0.0;
    sea.g = s->sys.GetGravitationalAcceleration().Length();
    if (n_omega > 0)
        sea.n_omega = n_omega;
    if (seed != 0)
        sea.seed = seed;

    switch (wave_type) {
        case 0:  // still water
            sea.type = "none";
            break;
        case 1:  // regular Airy wave
            if (period_or_tp <= 0.0)
                throw std::invalid_argument("omp_tdpf_set_waves: wave period must be > 0");
            sea.type = "regular";
            sea.amplitude = amp_or_hs;
            sea.omega = CH_2PI / period_or_tp;
            sea.direction_deg = dir_deg;
            break;
        case 2:   // JONSWAP irregular spectrum
        case 3: { // Pierson-Moskowitz irregular spectrum
            if (period_or_tp <= 0.0)
                throw std::invalid_argument("omp_tdpf_set_waves: peak period Tp must be > 0");
            sea.type = "irregular";
            chrono::fsi::tdpf::ChTdpfSeaStatePartition part;
            part.spectrum.type = (wave_type == 2) ? "jonswap" : "pierson_moskowitz";
            part.spectrum.Hs = amp_or_hs;
            part.spectrum.Tp = period_or_tp;
            part.spectrum.gamma = (gamma > 0.0) ? gamma : 3.3;
            part.spreading.type = "none";
            part.spreading.mean_direction_deg = dir_deg;
            sea.partitions.push_back(part);
            break;
        }
        default:
            throw std::invalid_argument("omp_tdpf_set_waves: wave_type must be 0=still, 1=regular, 2=JONSWAP, 3=PM");
    }

    s->tdpf->fluid->SetSeaState(sea);
    if (ramp_s > 0.0)
        s->tdpf->fluid->SetRampDuration(ramp_s);
    return 0;
    OMP_CATCH(-1)
}

int omp_tdpf_set_radiation(OmpSys* s, int method, double trunc_s) {
    if (!s || !s->tdpf || !s->tdpf->fluid) {
        if (s)
            s->err = "omp_tdpf_set_radiation: call omp_tdpf_create first";
        return -1;
    }
    OMP_TRY
    s->tdpf->fluid->SetRadiationMethod(method == 1 ? chrono::fsi::tdpf::ChTdpfRadiationMethod::STATE_SPACE
                                                   : chrono::fsi::tdpf::ChTdpfRadiationMethod::RIRF_CONVOLUTION);
    if (trunc_s > 0.0)
        s->tdpf->fluid->SetRadiationTruncationTime(trunc_s);
    return 0;
    OMP_CATCH(-1)
}

int omp_tdpf_initialize(OmpSys* s) {
    if (!s || !s->tdpf || !s->tdpf->fsi) {
        if (s)
            s->err = "omp_tdpf_initialize: call omp_tdpf_create first";
        return -1;
    }
    OMP_TRY
    if (s->tdpf->initialized)
        return 0;
    if (s->tdpf->has_custom_ref_points && !s->tdpf->ref_points.empty())
        s->tdpf->fsi->SetHydroReferencePoints(s->tdpf->ref_points);
    {
        // Initialize reads the hydro data file through HDF5, which is not built thread-safe: parallel
        // cases opening the same file at once crash inside H5Dopen. Serialize the read process-wide.
        static std::mutex hdf5_read_mutex;
        std::lock_guard<std::mutex> lock(hdf5_read_mutex);
        s->tdpf->fsi->Initialize();
    }
    s->tdpf->initialized = true;
    return 0;
    OMP_CATCH(-1)
}

int omp_tdpf_step(OmpSys* s, double dt) {
    if (!s || !s->tdpf || !s->tdpf->fsi) {
        if (s)
            s->err = "omp_tdpf_step: call omp_tdpf_create first";
        return -1;
    }
    OMP_TRY
    if (!s->tdpf->initialized)
        throw std::runtime_error("omp_tdpf_step: call omp_tdpf_initialize before stepping");
    s->lin.on = false;
    // same per-step set-up as omp_step: time loads at the end of the step, joint-limit solver, VI iterations
    PeriSetup(s);
    s->ApplyTimeLoads(s->sys.GetChTime() + dt);
    PrepareStepSolver(s);
    s->tdpf->fsi->DoStepDynamics(dt);
    return 0;
    OMP_CATCH(-1)
}

int omp_tdpf_body_force(OmpSys* s, int tdpf_body_idx, double out[6]) {
    if (!s || !s->tdpf || !s->tdpf->fsi || !out)
        return -1;
    OMP_TRY
    if (tdpf_body_idx < 0 || tdpf_body_idx >= s->tdpf->num_bodies)
        throw std::out_of_range("omp_tdpf_body_force: invalid TDPF body index");
    const ChVector3d& f = s->tdpf->fsi->GetFsiBodyForce(static_cast<size_t>(tdpf_body_idx));
    const ChVector3d& t = s->tdpf->fsi->GetFsiBodyTorque(static_cast<size_t>(tdpf_body_idx));
    out[0] = f.x();
    out[1] = f.y();
    out[2] = f.z();
    out[3] = t.x();
    out[4] = t.y();
    out[5] = t.z();
    return 0;
    OMP_CATCH(-1)
}

double omp_tdpf_wave_elevation(OmpSys* s, double x, double y) {
    return omp_guarded(s, 0.0, [&]() -> double {
        if (!s || !s->tdpf || !s->tdpf->fluid || !s->tdpf->initialized)
            return 0.0;
        return s->tdpf->fluid->GetWaveElevation(ChVector3d(x, y, 0.0));
    });
}

int omp_tdpf_wave_velocity(OmpSys* s, double x, double y, double z, double out[3]) {
    if (!s || !s->tdpf || !s->tdpf->fluid || !s->tdpf->initialized || !out)
        return -1;
    OMP_TRY
    ChVector3d v = s->tdpf->fluid->GetWaveVelocity(ChVector3d(x, y, z));
    out[0] = v.x();
    out[1] = v.y();
    out[2] = v.z();
    return 0;
    OMP_CATCH(-1)
}

#else  // !OMP_HAVE_FSI_TDPF

static int tdpf_unavailable(OmpSys* s) noexcept {
    omp_set_err(s,
                "OpenMultiPhysics was built without Chrono::FSI-TDPF "
                "(rebuild Chrono with CH_ENABLE_MODULE_FSI=ON and CH_ENABLE_MODULE_FSI_TDPF=ON)");
    return -1;
}

int omp_tdpf_available(void) { return 0; }
int omp_tdpf_create(OmpSys* s, const char*, double) { return tdpf_unavailable(s); }
int omp_tdpf_add_body(OmpSys* s, int, const char*, const double[3]) { return tdpf_unavailable(s); }
int omp_tdpf_set_waves(OmpSys* s, int, double, double, double, double, double, double, int, int) {
    return tdpf_unavailable(s);
}
int omp_tdpf_set_radiation(OmpSys* s, int, double) { return tdpf_unavailable(s); }
int omp_tdpf_initialize(OmpSys* s) { return tdpf_unavailable(s); }
int omp_tdpf_step(OmpSys* s, double) { return tdpf_unavailable(s); }
int omp_tdpf_body_force(OmpSys* s, int, double[6]) { return tdpf_unavailable(s); }
double omp_tdpf_wave_elevation(OmpSys*, double, double) { return 0.0; }
int omp_tdpf_wave_velocity(OmpSys* s, double, double, double, double[3]) { return tdpf_unavailable(s); }

#endif  // OMP_HAVE_FSI_TDPF

// -----------------------------------------------------------------------------
// 4. Chrono::Sensor wrapper (Metal / Vulkan / OptiX / CPU dynamic sensors)
// -----------------------------------------------------------------------------

#ifdef OMP_HAVE_SENSOR

namespace {
ChFrame<double> make_sensor_frame(const double pos[3], const double quat[4]) {
    ChVector3d p = pos ? ChVector3d(pos[0], pos[1], pos[2]) : VNULL;
    ChQuaterniond q = quat ? ChQuaterniond(quat[0], quat[1], quat[2], quat[3]) : QUNIT;
    if (q.Length2() > 1e-24)
        q.Normalize();
    else
        q = QUNIT;
    return ChFrame<double>(p, q);
}

std::shared_ptr<chrono::sensor::ChNoiseModel> make_noise_model(const double stdev[3]) {
    if (!stdev || (stdev[0] <= 0.0 && stdev[1] <= 0.0 && stdev[2] <= 0.0))
        return chrono_types::make_shared<chrono::sensor::ChNoiseNone>();
    return chrono_types::make_shared<chrono::sensor::ChNoiseNormal>(
        VNULL, ChVector3d(std::max(0.0, stdev[0]), std::max(0.0, stdev[1]), std::max(0.0, stdev[2])));
}

omp::SensorState& ensure_sensor_mgr(OmpSys* s) {
    if (!s->sensor) {
        s->sensor = std::make_shared<omp::SensorState>();
        s->sensor->mgr = chrono_types::make_shared<chrono::sensor::ChSensorManager>(&s->sys);
        s->sensor->mgr->SetVerbose(false);
    }
    return *s->sensor;
}
}  // namespace

int omp_sensor_available(void) {
#ifdef CHRONO_HAS_SENSOR_RENDER
    return 2;  // dynamic (IMU/GPS) + rendered (Camera/LiDAR/Radar) sensors available
#else
    return 1;  // dynamic (IMU/GPS) sensors only
#endif
}

int omp_sensor_manager_init(OmpSys* s, int max_engines, int verbose) {
    if (!s)
        return -1;
    OMP_TRY
    auto& st = ensure_sensor_mgr(s);
    if (max_engines > 0)
        st.mgr->SetMaxEngines(max_engines);
    st.mgr->SetVerbose(verbose != 0);
    return 0;
    OMP_CATCH(-1)
}

int omp_sensor_add_point_light(OmpSys* s, const double pos[3], const double color[3], double max_range) {
    if (!s)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    auto& st = ensure_sensor_mgr(s);
    if (st.mgr->scene) {
        ChVector3f p = pos ? ChVector3f((float)pos[0], (float)pos[1], (float)pos[2]) : ChVector3f(10.f, 10.f, 20.f);
        ChColor c = color ? ChColor((float)color[0], (float)color[1], (float)color[2]) : ChColor(1.f, 1.f, 1.f);
        st.mgr->scene->AddPointLight(p, c, static_cast<float>(max_range > 0.0 ? max_range : 500.0));
    }
    return 0;
#else
    (void)pos;
    (void)color;
    (void)max_range;
    s->err = "Chrono::Sensor was built without a ray-tracing render backend (Metal/Vulkan/OptiX)";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_add_camera(OmpSys* s,
                          int body_id,
                          float update_rate,
                          const double offset_pos[3],
                          const double offset_quat[4],
                          int width,
                          int height,
                          float hfov_rad,
                          int depth_mode) {
    if (!s)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    unsigned int w = static_cast<unsigned int>(std::max(1, width));
    unsigned int h = static_cast<unsigned int>(std::max(1, height));
    float rate = update_rate > 0.0f ? update_rate : 30.0f;
    float hfov = hfov_rad > 0.0f ? hfov_rad : static_cast<float>(CH_PI / 3.0);

    if (depth_mode != 0) {
        auto cam = chrono_types::make_shared<chrono::sensor::ChDepthCamera>(body, rate, pose, w, h, hfov, 1000.0f);
        cam->SetName("omp_depth_camera");
        cam->SetLag(0.0f);
        cam->SetCollectionWindow(0.0f);
        // ChDepthCamera already installs ChFilterDepthAccess (host depth buffer, read through
        // GetMostRecentBuffer<UserDepthBufferPtr>) followed by ChFilterDepthToRGBA8. A second access filter would
        // receive the RGBA8 buffer and fail the filter-graph type check.
        st.mgr->AddSensor(cam);
        st.sensors.push_back({omp::SensorState::Kind::DepthCamera, cam});
    } else {
        auto cam = chrono_types::make_shared<chrono::sensor::ChCameraSensor>(body, rate, pose, w, h, hfov);
        cam->SetName("omp_camera");
        cam->SetLag(0.0f);
        cam->SetCollectionWindow(0.0f);
        cam->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterRGBA8Access>());
        st.mgr->AddSensor(cam);
        st.sensors.push_back({omp::SensorState::Kind::Camera, cam});
    }
    return static_cast<int>(st.sensors.size()) - 1;
#else
    (void)body_id;
    (void)update_rate;
    (void)offset_pos;
    (void)offset_quat;
    (void)width;
    (void)height;
    (void)hfov_rad;
    (void)depth_mode;
    s->err = "Chrono::Sensor camera requires a ray-tracing render backend (Metal/Vulkan/OptiX)";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_visual_set_hapke(OmpSys* s,
                         int body_id,
                         float w,
                         float b,
                         float c,
                         float b_s0,
                         float h_s,
                         float phi,
                         float theta_p_deg) {
    if (!s)
        return -1;
    OMP_TRY
    auto body = s->Body(body_id);
    auto vmodel = body->GetVisualModel();
    if (!vmodel) {
        s->err = "omp_visual_set_hapke: body has no visual model";
        return -1;
    }
    const float theta_p_rad = static_cast<float>(static_cast<double>(theta_p_deg) * CH_DEG_TO_RAD);
    int updated = 0;
    for (const auto& inst : vmodel->GetShapeInstances()) {
        auto shape = inst.shape;
        if (!shape)
            continue;
        auto& mats = shape->GetMaterials();
        if (mats.empty()) {
            auto m = chrono_types::make_shared<ChVisualMaterial>();
            m->SetBSDF(::BSDFType::HAPKE);
            m->SetHapkeParameters(w, b, c, b_s0, h_s, phi, theta_p_rad);
            shape->AddMaterial(m);
            ++updated;
        } else {
            for (auto& m : mats) {
                if (!m)
                    continue;
                m->SetBSDF(::BSDFType::HAPKE);
                m->SetHapkeParameters(w, b, c, b_s0, h_s, phi, theta_p_rad);
                ++updated;
            }
        }
    }
    return updated;
    OMP_CATCH(-1)
}

int omp_sensor_add_phys_camera(OmpSys* s,
                               int body_id,
                               float update_rate,
                               const double offset_pos[3],
                               const double offset_quat[4],
                               int width,
                               int height,
                               int supersample,
                               float gamma) {
    if (!s)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_OPTIX
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    unsigned int w = static_cast<unsigned int>(std::max(1, width));
    unsigned int h = static_cast<unsigned int>(std::max(1, height));
    unsigned int spp = static_cast<unsigned int>(std::max(1, supersample));
    float rate = update_rate > 0.0f ? update_rate : 30.0f;
    float g = gamma > 0.0f ? gamma : 1.0f;

    auto cam = chrono_types::make_shared<chrono::sensor::ChPhysCameraSensor>(
        body, rate, pose, w, h, chrono::sensor::CameraLensModelType::PINHOLE, spp,
        false, false, false, false, false, false, false,
        chrono::sensor::Integrator::LEGACY, g, false, false);
    cam->SetName("omp_phys_camera");
    cam->SetLag(0.0f);
    cam->SetCollectionWindow(0.0f);
    // ChPhysCameraSensor terminates with ChFilterImageHalf4ToRGBA16 (RGBA16 output).
    cam->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterRGBA16Access>());
    st.mgr->AddSensor(cam);
    st.sensors.push_back({omp::SensorState::Kind::Camera, cam});
    return static_cast<int>(st.sensors.size()) - 1;
#else
    (void)body_id;
    (void)update_rate;
    (void)offset_pos;
    (void)offset_quat;
    (void)width;
    (void)height;
    (void)supersample;
    (void)gamma;
    s->err = "Chrono::Sensor ChPhysCameraSensor currently requires the OptiX render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_add_lidar(OmpSys* s,
                         int body_id,
                         float update_rate,
                         const double offset_pos[3],
                         const double offset_quat[4],
                         int h_samples,
                         int v_channels,
                         float hfov_rad,
                         float max_vert_rad,
                         float min_vert_rad,
                         float max_dist) {
    if (!s)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    float rate = update_rate > 0.0f ? update_rate : 10.0f;
    unsigned int w = static_cast<unsigned int>(std::max(1, h_samples));
    unsigned int h = static_cast<unsigned int>(std::max(1, v_channels));
    float hfov = hfov_rad > 0.0f ? hfov_rad : static_cast<float>(CH_2PI);
    float dmax = max_dist > 0.0f ? max_dist : 100.0f;

    auto lidar = chrono_types::make_shared<chrono::sensor::ChLidarSensor>(body, rate, pose, w, h, hfov, max_vert_rad,
                                                                          min_vert_rad, dmax);
    lidar->SetName("omp_lidar");
    lidar->SetLag(0.0f);
    lidar->SetCollectionWindow(0.0f);
    lidar->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterPCfromDepth>());
    lidar->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterXYZIAccess>());
    st.mgr->AddSensor(lidar);
    st.sensors.push_back({omp::SensorState::Kind::Lidar, lidar});
    return static_cast<int>(st.sensors.size()) - 1;
#else
    (void)body_id;
    (void)update_rate;
    (void)offset_pos;
    (void)offset_quat;
    (void)h_samples;
    (void)v_channels;
    (void)hfov_rad;
    (void)max_vert_rad;
    (void)min_vert_rad;
    (void)max_dist;
    s->err = "Chrono::Sensor LiDAR requires a ray-tracing render backend (Metal/Vulkan/OptiX)";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_add_radar(OmpSys* s,
                         int body_id,
                         float update_rate,
                         const double offset_pos[3],
                         const double offset_quat[4],
                         int h_samples,
                         int v_samples,
                         float hfov_rad,
                         float vfov_rad,
                         float max_dist) {
    if (!s)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    float rate = update_rate > 0.0f ? update_rate : 20.0f;
    unsigned int w = static_cast<unsigned int>(std::max(1, h_samples));
    unsigned int h = static_cast<unsigned int>(std::max(1, v_samples));
    float hfov = hfov_rad > 0.0f ? hfov_rad : static_cast<float>(CH_PI / 3.0);
    float vfov = vfov_rad > 0.0f ? vfov_rad : static_cast<float>(CH_PI / 6.0);
    float dmax = max_dist > 0.0f ? max_dist : 100.0f;

    auto radar = chrono_types::make_shared<chrono::sensor::ChRadarSensor>(body, rate, pose, w, h, hfov, vfov, dmax);
    radar->SetName("omp_radar");
    radar->SetLag(0.0f);
    radar->SetCollectionWindow(0.0f);
    radar->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterRadarXYZReturn>());
    radar->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterRadarXYZAccess>());
    st.mgr->AddSensor(radar);
    st.sensors.push_back({omp::SensorState::Kind::Radar, radar});
    return static_cast<int>(st.sensors.size()) - 1;
#else
    (void)body_id;
    (void)update_rate;
    (void)offset_pos;
    (void)offset_quat;
    (void)h_samples;
    (void)v_samples;
    (void)hfov_rad;
    (void)vfov_rad;
    (void)max_dist;
    s->err = "Chrono::Sensor radar requires a ray-tracing render backend (Metal/Vulkan/OptiX)";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_add_imu(OmpSys* s,
                       int kind,
                       int body_id,
                       float update_rate,
                       const double offset_pos[3],
                       const double offset_quat[4],
                       const double noise_stdev[3],
                       const double gps_ref[3]) {
    if (!s)
        return -1;
    OMP_TRY
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    float rate = update_rate > 0.0f ? update_rate : 100.0f;
    auto noise = make_noise_model(noise_stdev);

    if (kind == 0) {
        auto acc = chrono_types::make_shared<chrono::sensor::ChAccelerometerSensor>(body, rate, pose, noise);
        acc->SetName("omp_accelerometer");
        acc->SetLag(0.0f);
        acc->SetCollectionWindow(0.0f);
        acc->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterAccelAccess>());
        st.mgr->AddSensor(acc);
        st.sensors.push_back({omp::SensorState::Kind::Accel, acc});
    } else if (kind == 1) {
        auto gyro = chrono_types::make_shared<chrono::sensor::ChGyroscopeSensor>(body, rate, pose, noise);
        gyro->SetName("omp_gyroscope");
        gyro->SetLag(0.0f);
        gyro->SetCollectionWindow(0.0f);
        gyro->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterGyroAccess>());
        st.mgr->AddSensor(gyro);
        st.sensors.push_back({omp::SensorState::Kind::Gyro, gyro});
    } else if (kind == 2) {
        ChVector3d ref = gps_ref ? ChVector3d(gps_ref[0], gps_ref[1], gps_ref[2]) : ChVector3d(0.0, 0.0, 0.0);
        auto mag = chrono_types::make_shared<chrono::sensor::ChMagnetometerSensor>(body, rate, pose, noise, ref);
        mag->SetName("omp_magnetometer");
        mag->SetLag(0.0f);
        mag->SetCollectionWindow(0.0f);
        mag->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterMagnetAccess>());
        st.mgr->AddSensor(mag);
        st.sensors.push_back({omp::SensorState::Kind::Magnet, mag});
    } else {
        throw std::invalid_argument("omp_sensor_add_imu: kind must be 0=accel, 1=gyro, 2=magnetometer");
    }
    return static_cast<int>(st.sensors.size()) - 1;
    OMP_CATCH(-1)
}

int omp_sensor_add_gps(OmpSys* s,
                       int body_id,
                       float update_rate,
                       const double offset_pos[3],
                       const double offset_quat[4],
                       const double gps_ref[3],
                       const double noise_stdev[3]) {
    if (!s)
        return -1;
    OMP_TRY
    auto& st = ensure_sensor_mgr(s);
    auto body = s->Body(body_id);
    ChFrame<double> pose = make_sensor_frame(offset_pos, offset_quat);
    float rate = update_rate > 0.0f ? update_rate : 10.0f;
    ChVector3d ref = gps_ref ? ChVector3d(gps_ref[0], gps_ref[1], gps_ref[2]) : ChVector3d(0.0, 0.0, 0.0);
    auto noise = make_noise_model(noise_stdev);

    auto gps = chrono_types::make_shared<chrono::sensor::ChGPSSensor>(body, rate, pose, ref, noise);
    gps->SetName("omp_gps");
    gps->SetLag(0.0f);
    gps->SetCollectionWindow(0.0f);
    gps->PushFilter(chrono_types::make_shared<chrono::sensor::ChFilterGPSAccess>());
    st.mgr->AddSensor(gps);
    st.sensors.push_back({omp::SensorState::Kind::Gps, gps});
    return static_cast<int>(st.sensors.size()) - 1;
    OMP_CATCH(-1)
}

int omp_sensor_update(OmpSys* s) {
    if (!s)
        return -1;
    OMP_TRY
    if (!s->sensor || !s->sensor->mgr)
        return 0;
    s->sensor->mgr->Update();
    return 0;
    OMP_CATCH(-1)
}

int omp_sensor_get_camera_summary(OmpSys* s, int sid, double out[8]) {
    if (!s || !s->sensor || !out)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_camera_summary: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind == omp::SensorState::Kind::Camera) {
        auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserRGBA8BufferPtr>();
        if (!buf || !buf->Buffer || buf->Width == 0 || buf->Height == 0)
            return 0;
        const size_t npix = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
        double sr = 0.0, sg = 0.0, sb = 0.0;
        double min_l = 255.0, max_l = 0.0;
        for (size_t i = 0; i < npix; ++i) {
            const auto& px = buf->Buffer[i];
            sr += px.R;
            sg += px.G;
            sb += px.B;
            double l = 0.2126 * px.R + 0.7152 * px.G + 0.0722 * px.B;
            min_l = std::min(min_l, l);
            max_l = std::max(max_l, l);
        }
        out[0] = static_cast<double>(buf->Width);
        out[1] = static_cast<double>(buf->Height);
        out[2] = sr / static_cast<double>(npix);
        out[3] = sg / static_cast<double>(npix);
        out[4] = sb / static_cast<double>(npix);
        out[5] = min_l;
        out[6] = max_l;
        out[7] = static_cast<double>(buf->TimeStamp);
        return 1;
    } else if (entry.kind == omp::SensorState::Kind::DepthCamera) {
        auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserDepthBufferPtr>();
        if (!buf || !buf->Buffer || buf->Width == 0 || buf->Height == 0)
            return 0;
        const size_t npix = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
        double sum_d = 0.0, min_d = std::numeric_limits<double>::infinity(), max_d = 0.0;
        size_t valid = 0;
        // A ray that hits nothing returns the camera's maximum depth (min(max_depth, distance)): not a hit.
        double max_depth = std::numeric_limits<double>::infinity();
        if (auto dcam = std::dynamic_pointer_cast<chrono::sensor::ChDepthCamera>(entry.sensor))
            max_depth = static_cast<double>(dcam->GetMaxDepth());
        for (size_t i = 0; i < npix; ++i) {
            double d = static_cast<double>(buf->Buffer[i].depth);
            if (std::isfinite(d) && d > 0.0 && d < max_depth) {
                sum_d += d;
                min_d = std::min(min_d, d);
                max_d = std::max(max_d, d);
                ++valid;
            }
        }
        out[0] = static_cast<double>(buf->Width);
        out[1] = static_cast<double>(buf->Height);
        out[2] = valid > 0 ? sum_d / static_cast<double>(valid) : 0.0;
        out[3] = valid > 0 ? min_d : 0.0;
        out[4] = max_d;
        out[5] = static_cast<double>(valid) / static_cast<double>(npix);
        out[6] = 0.0;
        out[7] = static_cast<double>(buf->TimeStamp);
        return 1;
    }
    throw std::invalid_argument("omp_sensor_get_camera_summary: sensor is not a camera");
#else
    (void)sid;
    s->err = "Chrono::Sensor camera requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_camera_rgba(OmpSys* s,
                               int sid,
                               uint8_t* rgba_out,
                               int max_bytes,
                               int* width,
                               int* height,
                               double* timestamp) {
    if (width)
        *width = 0;
    if (height)
        *height = 0;
    if (timestamp)
        *timestamp = std::numeric_limits<double>::quiet_NaN();
    if (!s || !s->sensor)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_camera_rgba: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::Camera)
        throw std::invalid_argument("omp_sensor_get_camera_rgba: sensor is not a color RGBA camera");
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserRGBA8BufferPtr>();
    if (!buf || !buf->Buffer || buf->Width == 0 || buf->Height == 0)
        return 0;
    if (width)
        *width = static_cast<int>(buf->Width);
    if (height)
        *height = static_cast<int>(buf->Height);
    if (timestamp)
        *timestamp = static_cast<double>(buf->TimeStamp);
    const size_t npix = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
    const size_t total_bytes = npix * 4;
    if (!rgba_out)
        return static_cast<int>(total_bytes);
    const size_t max_pix = max_bytes > 0 ? static_cast<size_t>(max_bytes) / 4 : 0;
    const size_t n = std::min(npix, max_pix);
    for (size_t i = 0; i < n; ++i) {
        const auto& px = buf->Buffer[i];
        rgba_out[4 * i + 0] = px.R;
        rgba_out[4 * i + 1] = px.G;
        rgba_out[4 * i + 2] = px.B;
        rgba_out[4 * i + 3] = px.A;
    }
    return static_cast<int>(n * 4);
#else
    (void)sid;
    (void)rgba_out;
    (void)max_bytes;
    s->err = "Chrono::Sensor camera requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_camera_depth(OmpSys* s,
                                int sid,
                                float* depth_out,
                                int max_pixels,
                                int* width,
                                int* height,
                                double* timestamp) {
    if (width)
        *width = 0;
    if (height)
        *height = 0;
    if (timestamp)
        *timestamp = std::numeric_limits<double>::quiet_NaN();
    if (!s || !s->sensor)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_camera_depth: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::DepthCamera)
        throw std::invalid_argument("omp_sensor_get_camera_depth: sensor is not a depth camera");
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserDepthBufferPtr>();
    if (!buf || !buf->Buffer || buf->Width == 0 || buf->Height == 0)
        return 0;
    if (width)
        *width = static_cast<int>(buf->Width);
    if (height)
        *height = static_cast<int>(buf->Height);
    if (timestamp)
        *timestamp = static_cast<double>(buf->TimeStamp);
    const size_t npix = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
    if (!depth_out)
        return static_cast<int>(npix);
    const size_t n = max_pixels > 0 ? std::min(npix, static_cast<size_t>(max_pixels)) : 0;
    for (size_t i = 0; i < n; ++i) {
        depth_out[i] = buf->Buffer[i].depth;
    }
    return static_cast<int>(n);
#else
    (void)sid;
    (void)depth_out;
    (void)max_pixels;
    s->err = "Chrono::Sensor depth camera requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_lidar(OmpSys* s, int sid, float* xyzi_out, int max_pts, double* timestamp) {
    if (!s || !s->sensor)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_lidar: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::Lidar)
        throw std::invalid_argument("omp_sensor_get_lidar: sensor is not a LiDAR");
    if (timestamp)
        *timestamp = std::numeric_limits<double>::quiet_NaN();  // NaN: no scan available yet
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserXYZIBufferPtr>();
    if (!buf || !buf->Buffer)
        return 0;
    if (timestamp)
        *timestamp = static_cast<double>(buf->TimeStamp);
    // The point cloud is compacted: only the first Beam_return_count entries are returns. The buffer keeps its
    // Width x Height capacity (Metal / Vulkan backends), and the rest is uninitialised memory, not returns. A scan
    // without any return has Beam_return_count == 0.
    const size_t capacity = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
    const size_t total = std::min(capacity, static_cast<size_t>(buf->Beam_return_count));
    const size_t n = (xyzi_out && max_pts > 0) ? std::min(total, static_cast<size_t>(max_pts)) : 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& pt = buf->Buffer[i];
        xyzi_out[4 * i + 0] = pt.x;
        xyzi_out[4 * i + 1] = pt.y;
        xyzi_out[4 * i + 2] = pt.z;
        xyzi_out[4 * i + 3] = pt.intensity;
    }
    return static_cast<int>(xyzi_out ? n : total);
#else
    (void)sid;
    (void)xyzi_out;
    (void)max_pts;
    (void)timestamp;
    s->err = "Chrono::Sensor LiDAR requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_lidar_ts(OmpSys* s, int sid, double* timestamp) {
    if (timestamp)
        *timestamp = std::numeric_limits<double>::quiet_NaN();
    if (!s || !s->sensor)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_lidar_ts: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::Lidar)
        throw std::invalid_argument("omp_sensor_get_lidar_ts: sensor is not a LiDAR");
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserXYZIBufferPtr>();
    if (!buf || !buf->Buffer)
        return 0;
    if (timestamp)
        *timestamp = static_cast<double>(buf->TimeStamp);
    return 1;
#else
    (void)sid;
    s->err = "Chrono::Sensor LiDAR requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_radar(OmpSys* s, int sid, float* targets_out, int max_targets, double* timestamp) {
    if (!s || !s->sensor)
        return -1;
    OMP_TRY
#ifdef CHRONO_HAS_SENSOR_RENDER
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_radar: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::Radar)
        throw std::invalid_argument("omp_sensor_get_radar: sensor is not a Radar");
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserRadarXYZBufferPtr>();
    if (!buf || !buf->Buffer)
        return 0;
    if (timestamp)
        *timestamp = static_cast<double>(buf->TimeStamp);
    // Number of detections: the buffer holds Width x Height entries of which invalid_returns carry no detection (with
    // OptiX the width of the user buffer is already the detection count and invalid_returns is zero).
    const size_t capacity = static_cast<size_t>(buf->Width) * static_cast<size_t>(buf->Height);
    const size_t invalid = std::min(capacity, static_cast<size_t>(std::max(0, buf->invalid_returns)));
    const size_t total = capacity - invalid;
    const size_t n = (targets_out && max_targets > 0) ? std::min(total, static_cast<size_t>(max_targets)) : 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& t = buf->Buffer[i];
        targets_out[8 * i + 0] = t.x;
        targets_out[8 * i + 1] = t.y;
        targets_out[8 * i + 2] = t.z;
        targets_out[8 * i + 3] = t.vel_x;
        targets_out[8 * i + 4] = t.vel_y;
        targets_out[8 * i + 5] = t.vel_z;
        targets_out[8 * i + 6] = t.amplitude;
        targets_out[8 * i + 7] = t.objectId;
    }
    return static_cast<int>(targets_out ? n : total);
#else
    (void)sid;
    (void)targets_out;
    (void)max_targets;
    (void)timestamp;
    s->err = "Chrono::Sensor radar requires a ray-tracing render backend";
    return -1;
#endif
    OMP_CATCH(-1)
}

int omp_sensor_get_imu(OmpSys* s, int sid, double out[4]) {
    if (!s || !s->sensor || !out)
        return -1;
    OMP_TRY
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_imu: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind == omp::SensorState::Kind::Accel) {
        auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserAccelBufferPtr>();
        if (!buf || !buf->Buffer)
            return 0;
        out[0] = buf->Buffer[0].X;
        out[1] = buf->Buffer[0].Y;
        out[2] = buf->Buffer[0].Z;
        out[3] = static_cast<double>(buf->TimeStamp);
        return 1;
    } else if (entry.kind == omp::SensorState::Kind::Gyro) {
        auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserGyroBufferPtr>();
        if (!buf || !buf->Buffer)
            return 0;
        out[0] = buf->Buffer[0].Roll;
        out[1] = buf->Buffer[0].Pitch;
        out[2] = buf->Buffer[0].Yaw;
        out[3] = static_cast<double>(buf->TimeStamp);
        return 1;
    } else if (entry.kind == omp::SensorState::Kind::Magnet) {
        auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserMagnetBufferPtr>();
        if (!buf || !buf->Buffer)
            return 0;
        out[0] = buf->Buffer[0].X;
        out[1] = buf->Buffer[0].Y;
        out[2] = buf->Buffer[0].Z;
        out[3] = static_cast<double>(buf->TimeStamp);
        return 1;
    }
    throw std::invalid_argument("omp_sensor_get_imu: sensor is not an IMU (accel/gyro/magnetometer)");
    OMP_CATCH(-1)
}

int omp_sensor_get_gps(OmpSys* s, int sid, double out[4]) {
    if (!s || !s->sensor || !out)
        return -1;
    OMP_TRY
    if (sid < 0 || sid >= static_cast<int>(s->sensor->sensors.size()))
        throw std::out_of_range("omp_sensor_get_gps: invalid sensor id");
    const auto& entry = s->sensor->sensors[sid];
    if (entry.kind != omp::SensorState::Kind::Gps)
        throw std::invalid_argument("omp_sensor_get_gps: sensor is not a GPS");
    auto buf = entry.sensor->GetMostRecentBuffer<chrono::sensor::UserGPSBufferPtr>();
    if (!buf || !buf->Buffer)
        return 0;
    out[0] = buf->Buffer[0].Latitude;
    out[1] = buf->Buffer[0].Longitude;
    out[2] = buf->Buffer[0].Altitude;
    out[3] = buf->Buffer[0].Time;
    return 1;
    OMP_CATCH(-1)
}

#else  // !OMP_HAVE_SENSOR

static int sensor_unavailable(OmpSys* s) noexcept {
    omp_set_err(s,
                "OpenMultiPhysics was built without Chrono::Sensor "
                "(rebuild Chrono with CH_ENABLE_MODULE_SENSOR=ON)");
    return -1;
}

int omp_sensor_available(void) { return 0; }
int omp_sensor_manager_init(OmpSys* s, int, int) { return sensor_unavailable(s); }
int omp_sensor_add_point_light(OmpSys* s, const double[3], const double[3], double) { return sensor_unavailable(s); }
int omp_sensor_add_camera(OmpSys* s, int, float, const double[3], const double[4], int, int, float, int) {
    return sensor_unavailable(s);
}
int omp_visual_set_hapke(OmpSys* s, int, float, float, float, float, float, float, float) {
    return sensor_unavailable(s);
}
int omp_sensor_add_phys_camera(OmpSys* s, int, float, const double[3], const double[4], int, int, int, float) {
    return sensor_unavailable(s);
}
int omp_sensor_add_lidar(OmpSys* s, int, float, const double[3], const double[4], int, int, float, float, float, float) {
    return sensor_unavailable(s);
}
int omp_sensor_add_radar(OmpSys* s, int, float, const double[3], const double[4], int, int, float, float, float) {
    return sensor_unavailable(s);
}
int omp_sensor_add_imu(OmpSys* s, int, int, float, const double[3], const double[4], const double[3], const double[3]) {
    return sensor_unavailable(s);
}
int omp_sensor_add_gps(OmpSys* s, int, float, const double[3], const double[4], const double[3], const double[3]) {
    return sensor_unavailable(s);
}
int omp_sensor_update(OmpSys* s) { return sensor_unavailable(s); }
int omp_sensor_get_camera_summary(OmpSys* s, int, double[8]) { return sensor_unavailable(s); }
int omp_sensor_get_camera_rgba(OmpSys* s, int, uint8_t*, int, int* w, int* h, double* ts) {
    if (w)
        *w = 0;
    if (h)
        *h = 0;
    if (ts)
        *ts = std::numeric_limits<double>::quiet_NaN();
    return sensor_unavailable(s);
}
int omp_sensor_get_camera_depth(OmpSys* s, int, float*, int, int* w, int* h, double* ts) {
    if (w)
        *w = 0;
    if (h)
        *h = 0;
    if (ts)
        *ts = std::numeric_limits<double>::quiet_NaN();
    return sensor_unavailable(s);
}
int omp_sensor_get_lidar(OmpSys* s, int, float*, int, double*) { return sensor_unavailable(s); }
int omp_sensor_get_lidar_ts(OmpSys* s, int, double* ts) {
    if (ts)
        *ts = std::numeric_limits<double>::quiet_NaN();
    return sensor_unavailable(s);
}
int omp_sensor_get_radar(OmpSys* s, int, float*, int, double*) { return sensor_unavailable(s); }
int omp_sensor_get_imu(OmpSys* s, int, double[4]) { return sensor_unavailable(s); }
int omp_sensor_get_gps(OmpSys* s, int, double[4]) { return sensor_unavailable(s); }

#endif  // OMP_HAVE_SENSOR

// -----------------------------------------------------------------------------
// 4b. Per-body and per-pair contact wrench readout (always available; no Chrono::Sensor needed)
// -----------------------------------------------------------------------------
//
// Governing equations (SI units):
//   For each active contact i involving `body` (and `counterpart_body` when >= 0):
//     Contact frame A_i has X = normal (from objA to objB), Y/Z = tangential plane.
//     Local contact force f_loc,i = [f_n, f_u, f_v] [N], rolling/spinning torque tau_loc,i [N*m].
//     Sign s_i = -1 if target == objA, +1 if target == objB (Chrono convention).
//     World contact force on target:      F_i   = s_i * (A_i * f_loc,i)               [N]
//     Lever arm from target CoM:          r_i   = p_target,i - x_CoM(target)          [m]
//     World contact torque about CoM:     tau_i = r_i x F_i + s_i * (A_i * tau_loc,i) [N*m]
//     fn = sum_i |f_n,i|                                                              [N]
//     ft = sum_i hypot(f_u,i, f_v,i)                                                  [N]
//     F  = sum_i F_i,   T = sum_i tau_i,   n_contacts = active contact count (|f_loc| > 0 or |tau_loc| > 0)
//
// out[9] = [fn, ft, fx, fy, fz, tx, ty, tz, n_contacts]

namespace {
struct BatchContactWrenchCallback : public ChContactContainer::ReportContactCallback {
    struct Slot {
        const ChContactable* target = nullptr;
        const ChContactable* other = nullptr;
        ChVector3d com = VNULL;
        double sum_fn = 0.0;
        double sum_ft = 0.0;
        ChVector3d sum_f = VNULL;
        ChVector3d sum_t = VNULL;
        int n_active = 0;
    };
    std::vector<Slot> slots;

    bool OnReportContact(const ChVector3d& pA,
                         const ChVector3d& pB,
                         const ChMatrix33<>& plane_coord,
                         double,
                         double,
                         const ChVector3d& react_forces,
                         const ChVector3d& react_torques,
                         ChContactable* objA,
                         ChContactable* objB,
                         int) override {
        const double rf2 = react_forces.Length2();
        const double rt2 = react_torques.Length2();
        if (rf2 == 0.0 && rt2 == 0.0)
            return true;

        bool computed = false;
        double fn = 0.0;
        double ft = 0.0;
        ChVector3d f_world_base = VNULL;
        ChVector3d t_roll_base = VNULL;

        for (auto& sl : slots) {
            double sign = 0.0;
            ChVector3d pt = VNULL;
            if (sl.other) {
                if (objA == sl.target && objB == sl.other) {
                    sign = -1.0;
                    pt = pA;
                } else if (objB == sl.target && objA == sl.other) {
                    sign = 1.0;
                    pt = pB;
                } else {
                    continue;
                }
            } else {
                if (objA == sl.target && objB != sl.target) {
                    sign = -1.0;
                    pt = pA;
                } else if (objB == sl.target && objA != sl.target) {
                    sign = 1.0;
                    pt = pB;
                } else {
                    continue;
                }
            }
            if (!computed) {
                fn = std::abs(react_forces.x());
                ft = std::hypot(react_forces.y(), react_forces.z());
                f_world_base = plane_coord * react_forces;
                if (rt2 != 0.0)
                    t_roll_base = plane_coord * react_torques;
                computed = true;
            }
            const ChVector3d f_world = f_world_base * sign;
            const ChVector3d t_world =
                rt2 != 0.0 ? (Vcross(pt - sl.com, f_world) + t_roll_base * sign) : Vcross(pt - sl.com, f_world);

            sl.sum_fn += fn;
            sl.sum_ft += ft;
            sl.sum_f += f_world;
            sl.sum_t += t_world;
            ++sl.n_active;
        }
        return true;
    }
};
}  // namespace

int omp_contact_wrenches_batch(OmpSys* s,
                               int count,
                               const int* bodies,
                               const int* counterpart_bodies,
                               double* out_9n) {
    if (out_9n && count > 0) {
        std::fill(out_9n, out_9n + static_cast<size_t>(count) * 9, 0.0);
    }
    if (!s || count < 0 || (count > 0 && (!bodies || !counterpart_bodies || !out_9n)))
        return -1;
    if (count == 0)
        return 0;
    OMP_TRY
    const int nb = static_cast<int>(s->bodies.size());
    for (int i = 0; i < count; ++i) {
        if (bodies[i] < 0 || bodies[i] >= nb)
            throw std::out_of_range("omp_contact_wrenches_batch: invalid body id");
        if (counterpart_bodies[i] >= nb)
            throw std::out_of_range("omp_contact_wrenches_batch: invalid counterpart body id");
    }

    auto cc = s->sys.GetContactContainer();
    if (!cc)
        return 0;

    thread_local std::shared_ptr<BatchContactWrenchCallback> cb;
    if (!cb)
        cb = chrono_types::make_shared<BatchContactWrenchCallback>();
    cb->slots.resize(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        auto& sl = cb->slots[static_cast<size_t>(i)];
        const auto& b = s->bodies[bodies[i]];
        sl.target = static_cast<const ChContactable*>(b.get());
        sl.other = counterpart_bodies[i] >= 0
                       ? static_cast<const ChContactable*>(s->bodies[counterpart_bodies[i]].get())
                       : nullptr;
        sl.com = b->GetPos();
        sl.sum_fn = 0.0;
        sl.sum_ft = 0.0;
        sl.sum_f = VNULL;
        sl.sum_t = VNULL;
        sl.n_active = 0;
    }

    cc->ReportAllContacts(cb);
    for (int i = 0; i < count; ++i) {
        const auto& sl = cb->slots[static_cast<size_t>(i)];
        double* dst = out_9n + static_cast<size_t>(i) * 9;
        dst[0] = sl.sum_fn;
        dst[1] = sl.sum_ft;
        dst[2] = sl.sum_f.x();
        dst[3] = sl.sum_f.y();
        dst[4] = sl.sum_f.z();
        dst[5] = sl.sum_t.x();
        dst[6] = sl.sum_t.y();
        dst[7] = sl.sum_t.z();
        dst[8] = static_cast<double>(sl.n_active);
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_contact_wrench(OmpSys* s, int body, int counterpart_body, double out[9]) {
    return omp_contact_wrenches_batch(s, 1, &body, &counterpart_body, out);
}

// -----------------------------------------------------------------------------
// 5. Chrono::FMI ChExternalFmu Model-Exchange FMU import wrapper
// -----------------------------------------------------------------------------

#ifdef OMP_HAVE_FMI

int omp_fmi_available(void) { return 1; }

int omp_fmi_create(OmpSys* s,
                   const char* instance_name,
                   const char* fmu_path,
                   const char* unpack_dir,
                   char* err,
                   int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        if (!fmu_path || !*fmu_path) {
            put_err(err, errlen, "omp_fmi_create: fmu_path is required");
            return -1;
        }
        auto entry = std::make_unique<FmiEntry>();
        entry->fmu = chrono_types::make_shared<ChExternalFmu>();
        entry->fmu->SetVerbose(false);
        entry->fmu->Load(instance_name && *instance_name ? instance_name : "omp_fmu", fmu_path,
                         unpack_dir ? unpack_dir : "");
        if (s) {
            entry->parent_sys = s;
            s->sys.Add(entry->fmu);
        } else {
            entry->own_sys = std::make_unique<ChSystemSMC>();
            entry->own_sys->Add(entry->fmu);
        }
        std::lock_guard<std::mutex> lk(g_fmi_mu);
        for (size_t i = 0; i < g_fmus.size(); ++i) {
            if (!g_fmus[i]) {
                g_fmus[i] = std::move(entry);
                return static_cast<int>(i);
            }
        }
        g_fmus.push_back(std::move(entry));
        return static_cast<int>(g_fmus.size()) - 1;
    } catch (const std::exception& e) {
        put_err(err, errlen, e.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_set_param_real(int handle, const char* name, double value, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e) {
            put_err(err, errlen, "invalid FMI handle");
            return -1;
        }
        e->fmu->SetRealParameterValue(name ? name : "", value);
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_set_initial_state(int handle, const char* name, double value, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e) {
            put_err(err, errlen, "invalid FMI handle");
            return -1;
        }
        e->fmu->SetInitialCondition(name ? name : "", value);
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_initialize(int handle, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e) {
            put_err(err, errlen, "invalid FMI handle");
            return -1;
        }
        if (!e->initialized) {
            e->fmu->Initialize();
            e->initialized = true;
        }
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_set_real(int handle, const char* name, double value, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e) {
            put_err(err, errlen, "invalid FMI handle");
            return -1;
        }
        e->fmu->SetRealVariable(name ? name : "", value);
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_get_real(int handle, const char* name, double* value, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e || !value) {
            put_err(err, errlen, "invalid FMI handle or null output");
            return -1;
        }
        *value = e->fmu->GetRealVariable(name ? name : "");
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_step(int handle, double dt, char* err, int errlen) {
    if (err && errlen > 0)
        err[0] = 0;
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e) {
            put_err(err, errlen, "invalid FMI handle");
            return -1;
        }
        if (!e->initialized) {
            e->fmu->Initialize();
            e->initialized = true;
        }
        if (e->own_sys) {
            e->own_sys->DoStepDynamics(dt);
        } else if (e->parent_sys) {
            e->parent_sys->sys.DoStepDynamics(dt);
        }
        return 0;
    } catch (const std::exception& ex) {
        put_err(err, errlen, ex.what());
        return -1;
    } catch (...) {
        put_err(err, errlen, "unknown Chrono::FMI error");
        return -1;
    }
}

int omp_fmi_num_states(int handle) {
    try {
        FmiEntry* e = get_fmi(handle);
        return e ? static_cast<int>(e->fmu->GetNumStates()) : -1;
    } catch (...) {
        return -1;
    }
}

int omp_fmi_get_states(int handle, double* out, int max_n) {
    try {
        FmiEntry* e = get_fmi(handle);
        if (!e)
            return -1;
        const auto& y = e->fmu->GetStates();
        int n = static_cast<int>(y.size());
        if (out && max_n > 0) {
            int m = std::min(n, max_n);
            for (int i = 0; i < m; ++i)
                out[i] = y(i);
        }
        return n;
    } catch (...) {
        return -1;
    }
}

void omp_fmi_free(int handle) {
    try {
        std::unique_ptr<FmiEntry> dead;
        {
            std::lock_guard<std::mutex> lk(g_fmi_mu);
            if (handle < 0 || static_cast<size_t>(handle) >= g_fmus.size())
                return;
            dead = std::move(g_fmus[static_cast<size_t>(handle)]);
        }
        if (dead && dead->parent_sys && dead->fmu) {
            dead->parent_sys->sys.Remove(dead->fmu);
        }
    } catch (...) {
    }
}

#else  // !OMP_HAVE_FMI

static int fmi_unavailable(char* err, int errlen) {
    put_err(err, errlen,
            "OpenMultiPhysics was built without Chrono::FMI "
            "(rebuild Chrono with CH_ENABLE_MODULE_FMI=ON)");
    return -1;
}

int omp_fmi_available(void) { return 0; }
int omp_fmi_create(OmpSys*, const char*, const char*, const char*, char* err, int errlen) {
    return fmi_unavailable(err, errlen);
}
int omp_fmi_set_param_real(int, const char*, double, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_set_initial_state(int, const char*, double, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_initialize(int, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_set_real(int, const char*, double, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_get_real(int, const char*, double*, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_step(int, double, char* err, int errlen) { return fmi_unavailable(err, errlen); }
int omp_fmi_num_states(int) { return -1; }
int omp_fmi_get_states(int, double*, int) { return -1; }
void omp_fmi_free(int) {}

#endif  // OMP_HAVE_FMI

}  // extern "C"
