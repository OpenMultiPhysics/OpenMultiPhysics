// =============================================================================
// omp_fea — FEA beams, shells, solids, multiphysics parts, electrostatics,
// contact surfaces, stress/section queries, and node state/load APIs.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Cholesky>

#include "chrono/fea/ChBeamSectionCosserat.h"
#include "chrono/fea/ChBeamSectionEuler.h"
#include "chrono/fea/ChBeamSectionTaperedTimoshenko.h"
#include "chrono/fea/ChBeamSectionTaperedTimoshenkoFPM.h"
#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChContactSurfaceMesh.h"
#include "chrono/fea/ChContactSurfaceNodeCloud.h"
#include "chrono/fea/ChContactSurfaceSegmentSet.h"
#include "chrono/fea/ChContinuumElectrostatics.h"
#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChContinuumThermal.h"
#include "chrono/fea/ChElementBar.h"
#include "chrono/fea/ChElementBeamANCF_3243.h"
#include "chrono/fea/ChElementBeamANCF_3333.h"
#include "chrono/fea/ChElementBeamEuler.h"
#include "chrono/fea/ChElementBeamIGA.h"
#include "chrono/fea/ChElementBeamTaperedTimoshenko.h"
#include "chrono/fea/ChElementBeamTaperedTimoshenkoFPM.h"
#include "chrono/fea/ChElementCableANCF.h"
#include "chrono/fea/ChElementHexaANCF_3813.h"
#include "chrono/fea/ChElementHexaANCF_3813_9.h"
#include "chrono/fea/ChElementHexaANCF_3843.h"
#include "chrono/fea/ChElementHexaCorot_20.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChElementShellANCF_3443.h"
#include "chrono/fea/ChElementShellANCF_3833.h"
#include "chrono/fea/ChElementShellBST.h"
#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChElementSpring.h"
#include "chrono/fea/ChElementTetraCorot_10.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChLinkNodeNode.h"
#include "chrono/fea/ChMaterialBeamANCF.h"
#include "chrono/fea/ChMaterialHexaANCF.h"
#include "chrono/fea/ChMaterialShellANCF.h"
#include "chrono/fea/ChMaterialShellKirchhoff.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChNodeFEAcurv.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/fea/ChNodeFEAxyzDD.h"
#include "chrono/fea/ChNodeFEAxyzDDD.h"
#include "chrono/fea/ChNodeFEAxyzP.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8Face.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableSurface.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4Face.h"
#include "chrono/fea/multiphysics/ChLinkFieldNode.h"
#include "chrono/fea/multiphysics/ChLoaderHeatConvection.h"
#include "chrono/fea/multiphysics/ChLoaderHeatFlux.h"
#include "chrono/fea/multiphysics/ChLoaderHeatRadiation.h"
#include "chrono/fea/multiphysics/ChLoaderHeatVolumetricSource.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressCreep.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressSignorini.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/solver/ChConstraintNgeneric.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;
using namespace omp;

namespace {

int AncfSlopeCount(const std::shared_ptr<ChNodeFEAxyzD>& n) {
    if (std::dynamic_pointer_cast<ChNodeFEAxyzDDD>(n))
        return 3;
    if (std::dynamic_pointer_cast<ChNodeFEAxyzDD>(n))
        return 2;
    return 1;
}

ChVector3d AncfSlopeVec(const std::shared_ptr<ChNodeFEAxyzD>& n, int idx) {
    if (idx == 3)
        return std::static_pointer_cast<ChNodeFEAxyzDDD>(n)->GetSlope3();
    if (idx == 2)
        return std::static_pointer_cast<ChNodeFEAxyzDD>(n)->GetSlope2();
    return n->GetSlope1();
}

ChVariables* AncfSlopeVars(const std::shared_ptr<ChNodeFEAxyzD>& n, int idx) {
    if (idx == 3)
        return &std::static_pointer_cast<ChNodeFEAxyzDDD>(n)->VariablesSlope3();
    if (idx == 2)
        return &std::static_pointer_cast<ChNodeFEAxyzDD>(n)->VariablesSlope2();
    return &n->VariablesSlope1();
}

// Constrains ANCF director slope `slope_idx` (1=D, 2=DD, 3=DDD) of a ChNodeFEAxyzD/DD/DDD node to
// stay orthogonal to 1 or 2 unit directions fixed in `body` (C_m = (R_b * u_loc[m]) . d_k = 0).
// Leaves the slope magnitude |d_k| free so axial / cross-section Poisson stretch is not locked.
class OmpLinkAncfSlopeFrame : public ChLinkBase {
  public:
    OmpLinkAncfSlopeFrame() : m_slope_idx(1), m_ncons(0), m_react{0.0, 0.0} {}
    OmpLinkAncfSlopeFrame(const OmpLinkAncfSlopeFrame& other)
        : ChLinkBase(other),
          m_node(other.m_node),
          m_body(other.m_body),
          m_slope_idx(other.m_slope_idx),
          m_ncons(other.m_ncons),
          m_u_loc(other.m_u_loc),
          m_react(other.m_react) {}

    OmpLinkAncfSlopeFrame* Clone() const override { return new OmpLinkAncfSlopeFrame(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAxyzD> node,
                    std::shared_ptr<ChBodyFrame> body,
                    int slope_idx,
                    const std::vector<ChVector3d>& u_abs) {
        m_node = std::move(node);
        m_body = std::move(body);
        m_slope_idx = slope_idx;
        m_ncons = std::min<int>(2, (int)u_abs.size());
        ChVariables* va = AncfSlopeVars(m_node, m_slope_idx);
        ChVariables* vb = &m_body->Variables();
        for (int m = 0; m < m_ncons; ++m) {
            m_u_loc[m] = m_body->TransformDirectionParentToLocal(u_abs[m]).GetNormalized();
            m_cons[m].SetVariables(va, vb);
        }
    }

    unsigned int GetNumAffectedCoords() override { return 3 + 4; }
    unsigned int GetNumConstraintsBilateral() override { return (unsigned int)m_ncons; }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorDynamic<> C(m_ncons);
        ChMatrix33<> Aow(m_body->GetRot());
        ChVector3d d = AncfSlopeVec(m_node, m_slope_idx);
        for (int m = 0; m < m_ncons; ++m)
            C(m) = (Aow * m_u_loc[m]).Dot(d);
        return C;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }

    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        for (int m = 0; m < m_ncons; ++m)
            L(off_L + m) = m_react[m];
    }

    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        for (int m = 0; m < m_ncons; ++m)
            m_react[m] = L(off_L + m);
    }

    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (int m = 0; m < m_ncons; ++m)
            m_cons[m].AddJacobianTransposedTimesScalarInto(R, L(off_L + m) * c);
    }

    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double /*c_vel*/,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        ChMatrix33<> Aow(m_body->GetRot());
        ChVector3d d = AncfSlopeVec(m_node, m_slope_idx);
        for (int m = 0; m < m_ncons; ++m) {
            double v = c * (Aow * m_u_loc[m]).Dot(d);
            if (do_clamp)
                v = std::min(std::max(v, -recovery_clamp), recovery_clamp);
            Qc(off_L + m) += v;
        }
    }

    void IntToDescriptor(const unsigned int /*off_v*/,
                         const ChStateDelta& /*v*/,
                         const ChVectorDynamic<>& /*R*/,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int m = 0; m < m_ncons; ++m) {
            m_cons[m].SetLagrangeMultiplier(L(off_L + m));
            m_cons[m].SetRightHandSide(Qc(off_L + m));
        }
    }

    void IntFromDescriptor(const unsigned int /*off_v*/,
                           ChStateDelta& /*v*/,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int m = 0; m < m_ncons; ++m)
            L(off_L + m) = m_cons[m].GetLagrangeMultiplier();
    }

    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int m = 0; m < m_ncons; ++m)
            descriptor.InsertConstraint(&m_cons[m]);
    }

    void ConstraintsBiReset() override {
        for (int m = 0; m < m_ncons; ++m)
            m_cons[m].SetRightHandSide(0.0);
    }

    void ConstraintsBiLoad_C(double factor = 1.0, double /*recovery_clamp*/ = 0.1, bool /*do_clamp*/ = false) override {
        ChMatrix33<> Aow(m_body->GetRot());
        ChVector3d d = AncfSlopeVec(m_node, m_slope_idx);
        for (int m = 0; m < m_ncons; ++m)
            m_cons[m].SetRightHandSide(m_cons[m].GetRightHandSide() + factor * (Aow * m_u_loc[m]).Dot(d));
    }

    void ConstraintsBiLoad_Ct(double /*factor*/ = 1.0) override {}

    void LoadConstraintJacobians() override {
        ChMatrix33<> Aow(m_body->GetRot());
        ChVector3d d = AncfSlopeVec(m_node, m_slope_idx);
        ChVector3d Zo = Aow.transpose() * d;
        for (int m = 0; m < m_ncons; ++m) {
            ChVector3d w = Aow * m_u_loc[m];
            ChVector3d jrb = Vcross(m_u_loc[m], Zo);
            m_cons[m].Get_Cq_a().segment(0, 3) = w.eigen();
            m_cons[m].Get_Cq_b().segment(0, 3).setZero();
            m_cons[m].Get_Cq_b().segment(3, 3) = jrb.eigen();
        }
    }

    void ConstraintsFetch_react(double factor = 1.0) override {
        for (int m = 0; m < m_ncons; ++m)
            m_react[m] = m_cons[m].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(m_node->GetPos(), m_body->GetRot()); }
    ChFramed GetFrame2Abs() const override { return ChFramed(m_body->GetPos(), m_body->GetRot()); }
    ChWrenchd GetReaction1() const override { return {VNULL, -GetReaction2().torque}; }
    ChWrenchd GetReaction2() const override {
        ChMatrix33<> Aow(m_body->GetRot());
        ChVector3d Zo = Aow.transpose() * AncfSlopeVec(m_node, m_slope_idx);
        ChVector3d trq(0, 0, 0);
        for (int m = 0; m < m_ncons; ++m)
            trq += Vcross(m_u_loc[m], Zo) * m_react[m];
        return {VNULL, trq};
    }

    std::shared_ptr<ChNodeFEAxyzD> m_node;
    std::shared_ptr<ChBodyFrame> m_body;
    int m_slope_idx;
    int m_ncons;
    std::array<ChVector3d, 2> m_u_loc;
    std::array<double, 2> m_react;
    std::array<ChConstraintTwoGeneric, 2> m_cons;
};

// Welds ANCF director slope `slope_idx` (1=D, 2=DD, 3=DDD) of node1 to node2: d1 - sign * d2 = 0.
class OmpLinkAncfSlopeNode : public ChLinkBase {
  public:
    OmpLinkAncfSlopeNode() : m_slope_idx(1), m_sign(1.0), m_react(VNULL) {}
    OmpLinkAncfSlopeNode(const OmpLinkAncfSlopeNode& other)
        : ChLinkBase(other),
          m_node1(other.m_node1),
          m_node2(other.m_node2),
          m_slope_idx(other.m_slope_idx),
          m_sign(other.m_sign),
          m_react(other.m_react) {}

    OmpLinkAncfSlopeNode* Clone() const override { return new OmpLinkAncfSlopeNode(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAxyzD> node1,
                    std::shared_ptr<ChNodeFEAxyzD> node2,
                    int slope_idx,
                    double sign) {
        m_node1 = std::move(node1);
        m_node2 = std::move(node2);
        m_slope_idx = slope_idx;
        m_sign = sign;
        ChVariables* v1 = AncfSlopeVars(m_node1, m_slope_idx);
        ChVariables* v2 = AncfSlopeVars(m_node2, m_slope_idx);
        for (int k = 0; k < 3; ++k)
            m_cons[k].SetVariables(v1, v2);
    }

    unsigned int GetNumAffectedCoords() override { return 3 + 3; }
    unsigned int GetNumConstraintsBilateral() override { return 3; }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVector3d res = AncfSlopeVec(m_node1, m_slope_idx) - AncfSlopeVec(m_node2, m_slope_idx) * m_sign;
        ChVectorN<double, 3> C;
        C(0) = res.x();
        C(1) = res.y();
        C(2) = res.z();
        return C;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }

    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        L(off_L + 0) = m_react.x();
        L(off_L + 1) = m_react.y();
        L(off_L + 2) = m_react.z();
    }

    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        m_react.x() = L(off_L + 0);
        m_react.y() = L(off_L + 1);
        m_react.z() = L(off_L + 2);
    }

    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 3; ++k)
            m_cons[k].AddJacobianTransposedTimesScalarInto(R, L(off_L + k) * c);
    }

    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double /*c_vel*/,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        ChVector3d cres = (AncfSlopeVec(m_node1, m_slope_idx) - AncfSlopeVec(m_node2, m_slope_idx) * m_sign) * c;
        if (do_clamp) {
            cres.x() = std::min(std::max(cres.x(), -recovery_clamp), recovery_clamp);
            cres.y() = std::min(std::max(cres.y(), -recovery_clamp), recovery_clamp);
            cres.z() = std::min(std::max(cres.z(), -recovery_clamp), recovery_clamp);
        }
        Qc(off_L + 0) += cres.x();
        Qc(off_L + 1) += cres.y();
        Qc(off_L + 2) += cres.z();
    }

    void IntToDescriptor(const unsigned int /*off_v*/,
                         const ChStateDelta& /*v*/,
                         const ChVectorDynamic<>& /*R*/,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 3; ++k) {
            m_cons[k].SetLagrangeMultiplier(L(off_L + k));
            m_cons[k].SetRightHandSide(Qc(off_L + k));
        }
    }

    void IntFromDescriptor(const unsigned int /*off_v*/,
                           ChStateDelta& /*v*/,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 3; ++k)
            L(off_L + k) = m_cons[k].GetLagrangeMultiplier();
    }

    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int k = 0; k < 3; ++k)
            descriptor.InsertConstraint(&m_cons[k]);
    }

    void ConstraintsBiReset() override {
        for (int k = 0; k < 3; ++k)
            m_cons[k].SetRightHandSide(0.0);
    }

    void ConstraintsBiLoad_C(double factor = 1.0, double /*recovery_clamp*/ = 0.1, bool /*do_clamp*/ = false) override {
        ChVector3d res = AncfSlopeVec(m_node1, m_slope_idx) - AncfSlopeVec(m_node2, m_slope_idx) * m_sign;
        m_cons[0].SetRightHandSide(m_cons[0].GetRightHandSide() + factor * res.x());
        m_cons[1].SetRightHandSide(m_cons[1].GetRightHandSide() + factor * res.y());
        m_cons[2].SetRightHandSide(m_cons[2].GetRightHandSide() + factor * res.z());
    }

    void ConstraintsBiLoad_Ct(double /*factor*/ = 1.0) override {}

    void LoadConstraintJacobians() override {
        for (int k = 0; k < 3; ++k) {
            m_cons[k].Get_Cq_a().setZero();
            m_cons[k].Get_Cq_a()(k) = 1.0;
            m_cons[k].Get_Cq_b().setZero();
            m_cons[k].Get_Cq_b()(k) = -m_sign;
        }
    }

    void ConstraintsFetch_react(double factor = 1.0) override {
        m_react.x() = m_cons[0].GetLagrangeMultiplier() * factor;
        m_react.y() = m_cons[1].GetLagrangeMultiplier() * factor;
        m_react.z() = m_cons[2].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(m_node1->GetPos(), QUNIT); }
    ChFramed GetFrame2Abs() const override { return ChFramed(m_node2->GetPos(), QUNIT); }
    ChWrenchd GetReaction1() const override { return {VNULL, m_react}; }
    ChWrenchd GetReaction2() const override { return {VNULL, -m_react}; }

    std::shared_ptr<ChNodeFEAxyzD> m_node1;
    std::shared_ptr<ChNodeFEAxyzD> m_node2;
    int m_slope_idx;
    double m_sign;
    ChVector3d m_react;
    std::array<ChConstraintTwoGeneric, 3> m_cons;
};

// Returns true if `nd` belongs to an ANCF cable element (ChElementCableANCF).
bool IsCableAncfNode(OmpSys* s, const ChNodeFEAxyzD* nd) {
    for (const auto& part : s->parts) {
        if (part.code != OMP_ELEM_CABLE_ANCF)
            continue;
        for (const auto& el : part.elems) {
            if (auto c = std::dynamic_pointer_cast<ChElementCableANCF>(el)) {
                if (c->GetNodeA().get() == nd || c->GetNodeB().get() == nd)
                    return true;
            }
        }
    }
    return false;
}

// Adds director-slope orientation constraints between every nonzero ANCF slope vector on `nd`
// and `frame` (body or xyzrot node), keeping each slope's magnitude free.
void AddAncfFrameSlopeLinks(OmpSys* s,
                            const std::shared_ptr<ChNodeFEAxyzD>& nd,
                            const std::shared_ptr<ChBodyFrame>& frame) {
    if (nd->IsFixed() && !frame->Variables().IsActive())
        return;
    const int n_slopes = AncfSlopeCount(nd);
    for (int k = 1; k <= n_slopes; ++k) {
        ChVector3d d0 = AncfSlopeVec(nd, k);
        if (d0.Length2() < 1e-12)
            continue;
        ChMatrix33<> R;
        R.SetFromAxisX(d0);
        auto ls = chrono_types::make_shared<OmpLinkAncfSlopeFrame>();
        ls->Initialize(nd, frame, k, {R.GetAxisY(), R.GetAxisZ()});
        s->sys.Add(ls);
    }
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------- FEA

int omp_mesh_add(OmpSys* s, int auto_gravity) {
    OMP_TRY
    auto m = chrono_types::make_shared<ChMesh>();
    m->SetAutomaticGravity(auto_gravity != 0);
    s->sys.Add(m);
    s->meshes.push_back(m);
    s->mesh_modal.push_back(-1);
    return (int)s->meshes.size() - 1;
    OMP_CATCH(-1)
}

int omp_mesh_add_modal(OmpSys* s, int auto_gravity, int nmodes, int method, double alpha, double beta) {
    OMP_TRY
    ModalMesh mm;
    mm.assembly = chrono_types::make_shared<ChCmsAssembly>();
    s->sys.Add(mm.assembly);  // must belong to the system before meshes are attached
    mm.assembly->SetReductionType(method == 1 ? ChCmsAssembly::ReductionType::HERTING : ChCmsAssembly::ReductionType::CRAIG_BAMPTON);
    mm.assembly->SetInternalNodesUpdate(true);
    mm.assembly->SetModalAutomaticGravity(auto_gravity != 0);
    mm.internal = chrono_types::make_shared<ChMesh>();
    mm.boundary = chrono_types::make_shared<ChMesh>();
    mm.internal->SetAutomaticGravity(auto_gravity != 0);
    mm.boundary->SetAutomaticGravity(auto_gravity != 0);
    mm.assembly->AddInternalMesh(mm.internal);
    mm.assembly->AddMesh(mm.boundary);
    mm.nmodes = std::max(method == 1 ? 6 : 1, nmodes);
    mm.method = method;
    mm.alpha = alpha;
    mm.beta = beta;
    s->modal.push_back(mm);
    s->meshes.push_back(mm.internal);
    s->mesh_modal.push_back((int)s->modal.size() - 1);
    return (int)s->meshes.size() - 1;
    OMP_CATCH(-1)
}

}  // extern "C"

static std::shared_ptr<ChMesh> GetMesh(OmpSys* s, int mesh) {
    if (mesh < 0 || mesh >= (int)s->meshes.size())
        throw std::runtime_error("invalid mesh id");
    return s->meshes[mesh];
}

// Section 'up' direction of a beam with axis `tangent`: the requested one, or a global axis when it is
// (nearly) parallel to the beam axis, which would leave the section frame undefined. Nodes and elements
// must use the same rule.
static ChVector3d BeamYDir(const ChVector3d& tangent, const ChVector3d& ydir) {
    ChVector3d t = tangent.GetNormalized();
    for (const ChVector3d& c : {ydir, ChVector3d(0, 0, 1), ChVector3d(0, 1, 0), ChVector3d(1, 0, 0)}) {
        double n = c.Length();
        if (n > 0 && std::abs(t.Dot(c) / n) <= 0.999)
            return c;
    }
    return ChVector3d(0, 0, 1);
}

extern "C" {

int omp_beam_add(OmpSys* s, int mesh, int nel, const double a[3], const double b[3], const double ydir[3],
                 const double mat[8], int* first_node) {
    OMP_TRY
    auto sec = chrono_types::make_shared<ChBeamSectionEulerAdvanced>();
    sec->SetYoungModulus(mat[0]);
    sec->SetShearModulusFromPoisson(mat[1]);
    sec->SetDensity(mat[2]);
    if (mat[3] > 0.5)
        sec->SetAsCircularSection(mat[4]);
    else
        sec->SetAsRectangularSection(mat[4], mat[5]);
    double rg2 = (mat[3] > 0.5) ? (mat[4] * mat[4] / 16.0) : ((mat[4] * mat[4] + mat[5] * mat[5]) / 24.0);
    sec->SetArtificialJyyJzzFactor(1e-6 * std::max(rg2, 1e-8));
    sec->SetConsistentMassMatrix(true);
    sec->SetRayleighDampingAlpha(mat[6]);
    sec->SetRayleighDampingBeta(mat[7]);
    ChVector3d pa = V(a), pb = V(b);
    auto m = GetMesh(s, mesh);
    ChBuilderBeamEuler builder;
    builder.BuildBeam(m, sec, std::max(nel, 1), pa, pb, BeamYDir(pb - pa, V(ydir)));
    *first_node = (int)s->nodes.size();
    for (auto& n : builder.GetLastBeamNodes())
        s->AddNode(n, omp::NodeKind::XyzRot);
    FePart part;  // registered for the section-force outputs (omp_part_count() - 1)
    part.code = 0;
    part.mesh = m;
    for (auto& e : builder.GetLastBeamElements())
        part.elems.push_back(e);
    s->parts.push_back(part);
    return (int)builder.GetLastBeamNodes().size();
    OMP_CATCH(-1)
}

int omp_cable_add(OmpSys* s, int mesh, int nel, const double a[3], const double b[3], const double mat[4],
                  int* first_node) {
    OMP_TRY
    auto m = GetMesh(s, mesh);
    auto sec = chrono_types::make_shared<ChBeamSectionCableANCF>();
    sec->SetYoungModulus(mat[0]);
    sec->SetDensity(mat[1]);
    sec->SetDiameter(mat[2]);
    sec->SetRayleighDamping(mat[3]);
    ChBuilderCableANCF builder;
    builder.BuildBeam(m, sec, std::max(nel, 1), V(a), V(b));
    *first_node = (int)s->nodes.size();
    for (auto& n : builder.GetLastBeamNodes())
        s->AddNode(n, omp::NodeKind::Xyz);
    FePart part;  // registered for the section-force outputs (omp_part_count() - 1)
    part.code = 6;
    part.mesh = m;
    for (auto& e : builder.GetLastBeamElements())
        part.elems.push_back(e);
    s->parts.push_back(part);
    return (int)builder.GetLastBeamNodes().size();
    OMP_CATCH(-1)
}

int omp_plate_add(OmpSys* s, int mesh, const double origin[3], double lx, double ly, int nx, int ny,
                  const double mat[5], int* first_node) {
    OMP_TRY
    auto m = GetMesh(s, mesh);
    auto material = chrono_types::make_shared<ChMaterialShellReissnerIsothropic>(mat[3], mat[1], mat[2], 1.0, 0.01);
    if (mat[4] > 0) {
        auto damp = chrono_types::make_shared<ChDampingReissnerRayleigh>(material->GetElasticity(), mat[4]);
        material->SetDamping(damp);
    }
    nx = std::max(nx, 1);
    ny = std::max(ny, 1);
    *first_node = (int)s->nodes.size();
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> grid((nx + 1) * (ny + 1));
    for (int i = 0; i <= nx; i++) {
        for (int j = 0; j <= ny; j++) {
            ChVector3d p(origin[0] + lx * i / nx, origin[1] + ly * j / ny, origin[2]);
            auto n = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(p, QUNIT));
            n->GetInertia().setZero();
            n->SetMass(0);
            m->AddNode(n);
            grid[i * (ny + 1) + j] = n;
            s->AddNode(n, omp::NodeKind::XyzRot);
        }
    }
    auto at = [&](int i, int j) { return grid[i * (ny + 1) + j]; };
    FePart part;
    part.code = 20;
    part.mesh = m;
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            auto el = chrono_types::make_shared<ChElementShellReissner4>();
            el->SetNodes(at(i - 1, j - 1), at(i, j - 1), at(i, j), at(i - 1, j));
            el->AddLayer(mat[0], 0.0, material);
            m->AddElement(el);
            part.elems.push_back(el);
        }
    }
    s->parts.push_back(part);
    return (nx + 1) * (ny + 1);
    OMP_CATCH(-1)
}


}  // extern "C"

static std::shared_ptr<ChMaterialShellReissner> ReissnerMat(const double* m) {
    // m = [t, ortho, E, nu, Ex, Ey, nuxy, Gxy, Gxz, Gyz, rho, beta, fiber]
    std::shared_ptr<ChElasticityReissner> el;
    if (m[1] > 0.5)
        el = chrono_types::make_shared<ChElasticityReissnerOrthotropic>(m[4], m[5], m[6], m[7], m[8], m[9]);
    else
        el = chrono_types::make_shared<ChElasticityReissnerIsothropic>(m[2], m[3], 1.0, 0.01);
    auto mat = chrono_types::make_shared<ChMaterialShellReissner>(el);
    mat->SetDensity(m[10]);
    if (m[11] > 0)
        mat->SetDamping(chrono_types::make_shared<ChDampingReissnerRayleigh>(el, m[11]));
    return mat;
}

extern "C" {

int omp_fe_part_add(OmpSys* s, int mesh, int code, const double* xyz, int nnodes, const double* dirs,
                    const int* boundary, const int* conn, int nelem, int npe, const double* mat, int nmat,
                    int* first_node, int* part_id) {
    OMP_TRY
    auto M = [&](int i, double d = 0.0) { return i < nmat ? mat[i] : d; };
    auto m = GetMesh(s, mesh);
    int mi = s->mesh_modal[mesh];
    std::shared_ptr<ChMesh> bmesh = mi >= 0 ? s->modal[mi].boundary : m;
    auto P = [&](int i) { return ChVector3d(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]); };
    auto D = [&](int i) { return dirs ? ChVector3d(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]) : ChVector3d(0, 0, 1); };
    auto add_node = [&](std::shared_ptr<ChNodeFEAbase> n, int i, omp::NodeKind kind) {
        if (boundary && boundary[i])
            bmesh->AddNode(n);
        else
            m->AddNode(n);
        s->AddNode(std::move(n), kind);
    };
    *first_node = (int)s->nodes.size();
    FePart part;
    part.code = code;
    part.mesh = m;
    auto C = [&](int e, int k) { return conn[e * npe + k]; };
    if (code <= OMP_ELEM_SPRING) {
        // ---------------------------------------------------------------- 1D elements
        double E = M(0), nu = M(1), rho = M(2), wy = M(4), wz = M(5), alpha = M(6), beta = M(7);
        bool circ = M(3) > 0.5;
        ChVector3d ydir(M(8, 0), M(9, 1), M(10, 0));
        int order = (int)M(11, 3);
        double damping = M(12, 0.05);
        double dia = M(13, 0.01);
        double G = E / (2 * (1 + nu));
        double A = circ ? CH_PI * wy * wy / 4 : wy * wz;
        double Iy = circ ? CH_PI * std::pow(wy, 4) / 64 : wy * std::pow(wz, 3) / 12;
        double Iz = circ ? Iy : wz * std::pow(wy, 3) / 12;
        // torsion constant: polar moment for a circle, Roark's formula for a rectangle (as
        // ChBeamSectionEuler::SetAsRectangularSection)
        double Jt = Iy + Iz;
        if (!circ) {
            double tt = std::min(wy, wz), bb = std::max(wy, wz), r = tt / bb;
            Jt = bb * std::pow(tt, 3) * (1.0 / 3.0 - 0.210 * r * (1.0 - std::pow(r, 4) / 12.0));
        }
        // ANCF beam section (rectangular only): wy along the section Y axis (the nodes' D_y), wz along
        // Z; a circular section becomes the square of equal second moment of area (side 0.877·d)
        double sq = wy * std::pow(3.0 * CH_PI / 16.0, 0.25);
        double ty = circ ? sq : wy, tz = circ ? sq : wz;
        if (code == OMP_ELEM_BEAM_IGA) {
            // IGA: one B-spline through the polyline control points; use consistent mass matrix
            // so frequencies converge monotonically under h-refinement.
            ChElementBeamIGA::lumped_mass = false;
            auto sec = circ ? std::static_pointer_cast<ChBeamSectionCosserat>(chrono_types::make_shared<ChBeamSectionCosseratEasyCircular>(wy, E, G, rho))
                            : std::static_pointer_cast<ChBeamSectionCosserat>(chrono_types::make_shared<ChBeamSectionCosseratEasyRectangular>(wy, wz, E, G, rho));
            if (beta > 0)
                sec->SetDamping(chrono_types::make_shared<ChDampingCosseratRayleigh>(sec->GetElasticity(), beta));
            if (M(16) > 0.5) {
                // lumped elastoplastic section (ChPlasticityCosseratLumped): yield axial force and
                // bending / torsion moments with linear hardening
                auto pl = chrono_types::make_shared<ChPlasticityCosseratLumped>();
                double ny = M(17, 1e5), my = M(18, 1e3), h = M(19, 0.0);
                auto f = [](double v) { return chrono_types::make_shared<ChFunctionConst>(v); };
                pl->n_yeld_x = f(ny);
                pl->n_beta_x = f(h * E * A);
                pl->n_yeld_y = f(ny);
                pl->n_beta_y = f(h * G * A);
                pl->n_yeld_z = f(ny);
                pl->n_beta_z = f(h * G * A);
                pl->n_yeld_Mx = f(my);
                pl->n_beta_Mx = f(h * G * Jt);
                pl->n_yeld_My = f(my);
                pl->n_beta_My = f(h * E * Iy);
                pl->n_yeld_Mz = f(my);
                pl->n_beta_Mz = f(h * E * Iz);
                sec->SetPlasticity(pl);
            }
            std::vector<ChVector3d> pts;
            for (int i = 0; i < nnodes; i++)
                pts.push_back(P(i));
            order = std::max(1, std::min(order, nnodes - 1));
            ChLineBSpline spline(order, pts);
            ChBuilderBeamIGA builder;
            // modally reduced part: build apart, then put the control points of the connection areas
            // into the boundary mesh (one control point per input point) and the rest, with the
            // elements, into the internal mesh
            auto target = mi >= 0 ? chrono_types::make_shared<ChMesh>() : m;
            ChVector3d tangent(1, 0, 0);
            for (size_t i = 1; i < pts.size(); ++i) {
                if ((pts[i] - pts[0]).Length2() > 0) {
                    tangent = pts[i] - pts[0];
                    break;
                }
            }
            builder.BuildBeam(target, sec, spline, BeamYDir(tangent, ydir));
            if (mi >= 0) {
                int i = 0;
                for (auto& n : builder.GetLastBeamNodes()) {
                    if (boundary && i < nnodes && boundary[i])
                        bmesh->AddNode(n);
                    else
                        m->AddNode(n);
                    i++;
                }
                for (auto& e : builder.GetLastBeamElements())
                    m->AddElement(e);
            }
            for (auto& n : builder.GetLastBeamNodes())
                s->AddNode(n, omp::NodeKind::XyzRot);
            for (auto& e : builder.GetLastBeamElements())
                part.elems.push_back(e);
            s->parts.push_back(part);
            *part_id = (int)s->parts.size() - 1;
            return (int)builder.GetLastBeamNodes().size();
        }
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        const omp::NodeKind line_kind = (code == OMP_ELEM_BEAM_EULER || code == OMP_ELEM_BEAM_TIMOSHENKO || code == OMP_ELEM_BEAM_TIMOSHENKO_FPM) ? omp::NodeKind::XyzRot : omp::NodeKind::Xyz;
        for (int i = 0; i < nnodes; i++) {
            ChVector3d t = D(i);
            switch (code) {
                case OMP_ELEM_BEAM_EULER:
                case OMP_ELEM_BEAM_TIMOSHENKO:
                case OMP_ELEM_BEAM_TIMOSHENKO_FPM: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, BeamYDir(t, ydir));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(P(i), R));
                    break;
                }
                case OMP_ELEM_BEAM_ANCF_3243: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, BeamYDir(t, ydir));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), R.GetAxisX(), R.GetAxisY(), R.GetAxisZ());
                    break;
                }
                case OMP_ELEM_BEAM_ANCF_3333: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, BeamYDir(t, ydir));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDD>(P(i), R.GetAxisY(), R.GetAxisZ());
                    break;
                }
                case 6:
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzD>(P(i), t.GetNormalized());
                    break;
                default:
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyz>(P(i));
                    break;
            }
            add_node(nd[i], i, line_kind);
        }
        std::shared_ptr<ChBeamSectionEuler> esec;
        std::shared_ptr<ChBeamSectionTaperedTimoshenkoAdvancedGeneric> tsec;
        std::shared_ptr<ChBeamSectionTaperedTimoshenkoAdvancedGenericFPM> fsec;
        std::shared_ptr<ChMaterialBeamANCF> amat;
        std::shared_ptr<ChBeamSectionCableANCF> csec;
        if (code == OMP_ELEM_BEAM_EULER) {
            bool is_rayleigh = (M(20) > 0.5 && M(20) < 1.5);
            bool is_explicit_euler = (M(20) >= 1.5);
            if (is_rayleigh) {
                // Rayleigh beam: Euler-Bernoulli with the physical rotary inertia of the section
                if (circ)
                    esec = chrono_types::make_shared<ChBeamSectionRayleighEasyCircular>(wy, E, G, rho);
                else
                    esec = chrono_types::make_shared<ChBeamSectionRayleighEasyRectangular>(wy, wz, E, G, rho);
                esec->SetArtificialJyyJzzFactor(0.0);
            } else {
                auto ea = chrono_types::make_shared<ChBeamSectionEulerAdvanced>();
                ea->SetYoungModulus(E);
                ea->SetShearModulusFromPoisson(nu);
                ea->SetDensity(rho);
                if (circ)
                    ea->SetAsCircularSection(wy);
                else
                    ea->SetAsRectangularSection(wy, wz);
                esec = ea;
                if (!is_explicit_euler) {
                    // Replace Chrono's dimensional 0.002 m^2 artificial rotary inertia with a tiny
                    // dimensionless SPD regularization (1e-6 * r_g^2): eliminates the -c/L^2 modal
                    // bias (< 5e-8 relative shift) while keeping M nonsingular for HHT StateSolveA
                    // and dense generalized eigensolves. Explicit integrators retain Chrono's
                    // 1/500 lumped rotational inertia for M^-1 diagonal lumping stability.
                    double rg2 = (A > 0.0) ? 0.5 * (Iy + Iz) / A : 1e-4;
                    esec->SetArtificialJyyJzzFactor(1e-6 * std::max(rg2, 1e-8));
                    esec->SetConsistentMassMatrix(true);
                }
            }
            esec->SetRayleighDampingAlpha(alpha);
            esec->SetRayleighDampingBeta(beta);
        } else if (code == OMP_ELEM_BEAM_TIMOSHENKO) {
            DampingCoefficients dc;
            // Chrono's Timoshenko damping matrix computes R = B^T K B = b^2 * K (Bauchau convention),
            // so pass sqrt(beta) to obtain standard Rayleigh stiffness damping beta * K.
            double b_sqrt = std::sqrt(std::max(0.0, beta));
            dc.bt = dc.bx = dc.by = dc.bz = b_sqrt;
            dc.alpha = alpha;
            // Cowper (1966) Poisson-dependent Timoshenko shear correction factors:
            //   circle:    k = 6*(1 + nu) / (7 + 6*nu)
            //   rectangle: k = 10*(1 + nu) / (12 + 11*nu)
            const double k = circ ? (6.0 * (1.0 + nu) / (7.0 + 6.0 * nu))
                                  : (10.0 * (1.0 + nu) / (12.0 + 11.0 * nu));
            auto sec = chrono_types::make_shared<ChBeamSectionTimoshenkoAdvancedGeneric>(E * A, G * Jt,E * Iy, E * Iz, k * G * A, k * G * A, dc, 0, 0, 0, 0, 0,
                                                                                       rho * A, rho * Iy, rho * Iz, 0, 0, 0, 0);
            sec->SetArtificialJyyJzzFactor(0.0);
            if (circ)
                sec->SetDrawCircularRadius(0.5 * wy);
            else
                sec->SetDrawThickness(wy, wz);
            tsec = chrono_types::make_shared<ChBeamSectionTaperedTimoshenkoAdvancedGeneric>();
            tsec->SetLumpedMassMatrixType(false);
            tsec->SetSectionA(sec);
            tsec->SetSectionB(sec);
        } else if (code == OMP_ELEM_BEAM_TIMOSHENKO_FPM) {
            const double k = circ ? (6.0 * (1.0 + nu) / (7.0 + 6.0 * nu))
                                  : (10.0 * (1.0 + nu) / (12.0 + 11.0 * nu));
            auto sec = chrono_types::make_shared<ChBeamSectionTimoshenkoAdvancedGenericFPM>();
            sec->SetMassMatrixFPM(rho * A, rho * Iy, rho * Iz, 0, 0, 0);
            ChMatrixNM<double, 6, 6> K;
            K.setZero();
            K(0, 0) = E * A;
            K(1, 1) = k * G * A;
            K(2, 2) = k * G * A;
            K(3, 3) = G * Jt;
            K(4, 4) = E * Iy;
            K(5, 5) = E * Iz;
            sec->SetStiffnessMatrixFPM(K);
            DampingCoefficients dc;
            double b_sqrt = std::sqrt(std::max(0.0, beta));
            dc.bt = dc.bx = dc.by = dc.bz = b_sqrt;
            dc.alpha = alpha;
            sec->SetRayleighDamping(dc);
            sec->SetArtificialJyyJzzFactor(0.0);
            if (circ)
                sec->SetDrawCircularRadius(0.5 * wy);
            else
                sec->SetDrawThickness(wy, wz);
            fsec = chrono_types::make_shared<ChBeamSectionTaperedTimoshenkoAdvancedGenericFPM>();
            fsec->SetLumpedMassMatrixType(false);
            fsec->SetSectionA(sec);
            fsec->SetSectionB(sec);
        } else if (code == OMP_ELEM_BEAM_ANCF_3243 || code == OMP_ELEM_BEAM_ANCF_3333) {
            double k1 = 10 * (1 + nu) / (12 + 11 * nu);
            amat = chrono_types::make_shared<ChMaterialBeamANCF>(rho, E, nu, k1, k1);
        } else if (code == OMP_ELEM_CABLE_ANCF) {
            csec = chrono_types::make_shared<ChBeamSectionCableANCF>();
            csec->SetYoungModulus(E);
            csec->SetDensity(rho);
            csec->SetDiameter(dia);
            csec->SetRayleighDamping(beta);
        }
        for (int e = 0; e < nelem; e++) {
            auto a = nd[C(e, 0)];
            auto b = nd[C(e, 1)];
            double L = (P(C(e, 1)) - P(C(e, 0))).Length();
            std::shared_ptr<ChElementBase> el;
            switch (code) {
                case OMP_ELEM_BEAM_EULER: {
                    auto na = std::static_pointer_cast<ChNodeFEAxyzrot>(a), nb = std::static_pointer_cast<ChNodeFEAxyzrot>(b);
                    ChMatrix33<> mrot;
                    ChVector3d ax = nb->Frame().GetPos() - na->Frame().GetPos();
                    mrot.SetFromAxisX(ax, BeamYDir(ax, ydir));
                    ChQuaterniond er = mrot.GetQuaternion();
                    auto x = chrono_types::make_shared<ChElementBeamEuler>();
                    x->SetNodes(na, nb);
                    // nodes shared by elements of different directions (polyline corners, curves)
                    x->SetNodeAreferenceRot(er.GetConjugate() * na->Frame().GetRot());
                    x->SetNodeBreferenceRot(er.GetConjugate() * nb->Frame().GetRot());
                    x->SetSection(esec);
                    el = x;
                    break;
                }
                case OMP_ELEM_BEAM_TIMOSHENKO:
                case OMP_ELEM_BEAM_TIMOSHENKO_FPM: {
                    auto na = std::static_pointer_cast<ChNodeFEAxyzrot>(a), nb = std::static_pointer_cast<ChNodeFEAxyzrot>(b);
                    ChMatrix33<> mrot;
                    ChVector3d ax = nb->Frame().GetPos() - na->Frame().GetPos();
                    mrot.SetFromAxisX(ax, BeamYDir(ax, ydir));
                    ChQuaterniond er = mrot.GetQuaternion();
                    if (code == OMP_ELEM_BEAM_TIMOSHENKO) {
                        auto x = chrono_types::make_shared<ChElementBeamTaperedTimoshenko>();
                        x->SetNodes(na, nb);
                        x->SetNodeAreferenceRot(er.GetConjugate() * na->Frame().GetRot());
                        x->SetNodeBreferenceRot(er.GetConjugate() * nb->Frame().GetRot());
                        x->SetTaperedSection(tsec);
                        el = x;
                    } else {
                        auto x = chrono_types::make_shared<ChElementBeamTaperedTimoshenkoFPM>();
                        x->SetNodes(na, nb);
                        x->SetNodeAreferenceRot(er.GetConjugate() * na->Frame().GetRot());
                        x->SetNodeBreferenceRot(er.GetConjugate() * nb->Frame().GetRot());
                        x->SetTaperedSection(fsec);
                        el = x;
                    }
                    break;
                }
                case OMP_ELEM_BEAM_ANCF_3243: {
                    auto x = chrono_types::make_shared<ChElementBeamANCF_3243>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDDD>(a), std::static_pointer_cast<ChNodeFEAxyzDDD>(b));
                    x->SetDimensions(L, ty, tz);
                    x->SetMaterial(amat);
                    x->SetAlphaDamp(damping);
                    el = x;
                    break;
                }
                case OMP_ELEM_BEAM_ANCF_3333: {
                    auto c = nd[C(e, 2)];
                    auto x = chrono_types::make_shared<ChElementBeamANCF_3333>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDD>(a), std::static_pointer_cast<ChNodeFEAxyzDD>(b), std::static_pointer_cast<ChNodeFEAxyzDD>(c));
                    x->SetDimensions(L, ty, tz);
                    x->SetMaterial(amat);
                    x->SetAlphaDamp(damping);
                    el = x;
                    break;
                }
                case OMP_ELEM_CABLE_ANCF: {
                    auto x = chrono_types::make_shared<ChElementCableANCF>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzD>(a), std::static_pointer_cast<ChNodeFEAxyzD>(b));
                    x->SetSection(csec);
                    el = x;
                    break;
                }
                case OMP_ELEM_BAR: {
                    auto x = chrono_types::make_shared<ChElementBar>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyz>(a), std::static_pointer_cast<ChNodeFEAxyz>(b));
                    x->SetArea(CH_PI * dia * dia / 4);
                    x->SetYoungModulus(E);
                    x->SetDensity(rho);
                    x->SetRayleighDamping(beta);
                    el = x;
                    break;
                }
                case OMP_ELEM_SPRING: {
                    auto x = chrono_types::make_shared<ChElementSpring>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyz>(a), std::static_pointer_cast<ChNodeFEAxyz>(b));
                    x->SetSpringCoefficient(M(14, 1e4));
                    x->SetDampingCoefficient(M(15, 10));
                    el = x;
                    break;
                }
            }
            m->AddElement(el);
            part.elems.push_back(el);
        }
    } else if (code >= OMP_ELEM_SHELL_REISSNER4 && code <= OMP_ELEM_SHELL_BST) {
        // ---------------------------------------------------------------- shells
        double t = M(0), rho = M(10), damp = M(11), fiber = M(12) * CH_DEG_TO_RAD;
        bool ortho = M(1) > 0.5;
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        const omp::NodeKind shell_kind = (code == OMP_ELEM_SHELL_REISSNER4) ? omp::NodeKind::XyzRot : omp::NodeKind::Xyz;
        for (int i = 0; i < nnodes; i++) {
            ChVector3d n = D(i);
            switch (code) {
                case OMP_ELEM_SHELL_REISSNER4: {
                    // node frame: Z = shell normal
                    auto r = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(P(i), QuatZ(n)));
                    r->GetInertia().setZero();
                    r->SetMass(0);
                    nd[i] = r;
                    break;
                }
                case 21:
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzD>(P(i), n.GetNormalized());
                    break;
                case OMP_ELEM_SHELL_ANCF_3443: {
                    ChMatrix33<> R(QuatZ(n));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), R.GetAxisX(), R.GetAxisY(), R.GetAxisZ());
                    break;
                }
                case 23:
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDD>(P(i), n.GetNormalized(), VNULL);
                    break;
                default:
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyz>(P(i));
                    break;
            }
            add_node(nd[i], i, shell_kind);
        }
        std::shared_ptr<ChMaterialShellReissner> rmat;
        std::shared_ptr<ChMaterialShellANCF> amat;
        std::shared_ptr<ChMaterialShellKirchhoff> kmat;
        if (code == OMP_ELEM_SHELL_REISSNER4)
            rmat = ReissnerMat(mat);
        else if (code == OMP_ELEM_SHELL_BST) {
            std::shared_ptr<ChElasticityKirchhoff> el;
            if (ortho)
                el = chrono_types::make_shared<ChElasticityKirchhoffOrthotropic>(M(4), M(5), M(6), M(7));
            else
                el = chrono_types::make_shared<ChElasticityKirchhoffIsothropic>(M(2), M(3));
            kmat = chrono_types::make_shared<ChMaterialShellKirchhoff>(el);
            kmat->SetDensity(rho);
            if (damp > 0)
                kmat->SetDamping(chrono_types::make_shared<ChDampingKirchhoffRayleigh>(el, damp));
        } else {
            if (ortho)
                amat = chrono_types::make_shared<ChMaterialShellANCF>(rho, ChVector3d(M(4), M(5), M(5)), ChVector3d(M(6), M(6), M(6)), ChVector3d(M(7), M(8), M(9)));
            else
                amat = chrono_types::make_shared<ChMaterialShellANCF>(rho, M(2), M(3));
        }
        for (int e = 0; e < nelem; e++) {
            std::shared_ptr<ChElementBase> el;
            auto q = [&](int k) { return nd[C(e, k)]; };
            // element dimensions of the ANCF quadrilaterals (BST rows hold -1 for missing neighbour nodes)
            double dx = 0, dy = 0;
            if (code >= OMP_ELEM_SHELL_ANCF_3423 && code <= OMP_ELEM_SHELL_ANCF_3833) {
                dx = 0.5 * ((P(C(e, 1)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 3 % npe))).Length());
                dy = npe >= 4 ? 0.5 * ((P(C(e, 3)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 1))).Length()) : dx;
            }
            switch (code) {
                case OMP_ELEM_SHELL_REISSNER4: {
                    auto x = chrono_types::make_shared<ChElementShellReissner4>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzrot>(q(0)), std::static_pointer_cast<ChNodeFEAxyzrot>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzrot>(q(2)), std::static_pointer_cast<ChNodeFEAxyzrot>(q(3)));
                    x->AddLayer(t, fiber, rmat);
                    el = x;
                    break;
                }
                case OMP_ELEM_SHELL_ANCF_3423: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3423>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzD>(q(0)), std::static_pointer_cast<ChNodeFEAxyzD>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzD>(q(2)), std::static_pointer_cast<ChNodeFEAxyzD>(q(3)));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case OMP_ELEM_SHELL_ANCF_3443: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3443>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDDD>(q(0)), std::static_pointer_cast<ChNodeFEAxyzDDD>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzDDD>(q(2)), std::static_pointer_cast<ChNodeFEAxyzDDD>(q(3)));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case OMP_ELEM_SHELL_ANCF_3833: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3833>();
                    auto g = [&](int k) { return std::static_pointer_cast<ChNodeFEAxyzDD>(q(k)); };
                    x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case OMP_ELEM_SHELL_BST: {
                    auto x = chrono_types::make_shared<ChElementShellBST>();
                    auto g = [&](int k) -> std::shared_ptr<ChNodeFEAxyz> {
                        int i = C(e, k);
                        return i < 0 ? nullptr : std::static_pointer_cast<ChNodeFEAxyz>(nd[i]);
                    };
                    x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5));
                    x->AddLayer(t, fiber, kmat);
                    el = x;
                    break;
                }
            }
            m->AddElement(el);
            part.elems.push_back(el);
        }
    } else if (code >= OMP_ELEM_TETRA_4 && code <= OMP_ELEM_TETRA_4_P) {
        // ---------------------------------------------------------------- solids
        // ANCF 3843: the nodal gradients are the position gradients dr/dX, dr/dY, dr/dZ with respect to the
        // element's own reference axes (X from node 0 to 1, Y from 0 to 3, Z from 0 to 4; the shape functions
        // scale them by the element lengths). They define the reference configuration, so for a brick that is
        // not aligned with the global axes they are its edge directions: at a corner of a trilinear hexahedron
        // dr/dxi is exactly the edge vector to the neighbour corner, hence dr/dX = (P_hi - P_lo) / length.
        // A node shared by several elements gets the mean over them (exact for a conforming brick mesh).
        std::vector<std::array<ChVector3d, 3>> slope;
        if (code == OMP_ELEM_HEXA_ANCF_3843) {
            // edges (low, high corner) along X, Y, Z; every corner lies on one edge per axis
            static const int edge[3][4][2] = {{{0, 1}, {3, 2}, {4, 5}, {7, 6}}, {{0, 3}, {1, 2}, {4, 7}, {5, 6}}, {{0, 4}, {1, 5}, {2, 6}, {3, 7}}};
            static const int corner_edge[3][8] = {{0, 0, 1, 1, 2, 2, 3, 3}, {0, 1, 1, 0, 2, 3, 3, 2}, {0, 1, 2, 3, 0, 1, 2, 3}};
            std::vector<int> cnt(nnodes, 0);
            slope.assign(nnodes, std::array<ChVector3d, 3>{VNULL, VNULL, VNULL});
            for (int e = 0; e < nelem; e++) {
                ChVector3d g[3][4];
                for (int a = 0; a < 3; a++) {
                    double len = 0;
                    for (int k = 0; k < 4; k++) {
                        g[a][k] = P(C(e, edge[a][k][1])) - P(C(e, edge[a][k][0]));
                        len += g[a][k].Length() / 4;
                    }
                    if (len <= 0)
                        throw std::runtime_error("ANCF 3843 hexahedron with a zero-length edge in element " + std::to_string(e));
                    for (int k = 0; k < 4; k++) {
                        g[a][k] /= len;
                        slope[C(e, edge[a][k][0])][a] += g[a][k];
                        slope[C(e, edge[a][k][1])][a] += g[a][k];
                    }
                }
                for (int k = 0; k < 8; k++) {
                    cnt[C(e, k)]++;
                    // det(J0) > 0 at every corner: right-handed node order and a non-degenerate brick
                    if (Vdot(g[0][corner_edge[0][k]], Vcross(g[1][corner_edge[1][k]], g[2][corner_edge[2][k]])) <= 1e-6)
                        throw std::runtime_error("ANCF 3843 hexahedron " + std::to_string(e) + " has det(J0) <= 0 at corner " + std::to_string(k) +
                                                 ": the node order must be right-handed (0-1-2-3 counter-clockwise seen from the face 4-5-6-7)");
                }
            }
            for (int i = 0; i < nnodes; i++) {
                if (cnt[i] == 0) {
                    // node of no element: global axes
                    slope[i] = {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1)};
                    continue;
                }
                for (int a = 0; a < 3; a++)
                    slope[i][a] /= cnt[i];
                if (Vdot(slope[i][0], Vcross(slope[i][1], slope[i][2])) <= 1e-6)
                    throw std::runtime_error("ANCF 3843: the elements sharing node " + std::to_string(i) + " have inconsistent edge directions (det(J0) <= 0)");
            }
        }
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        const omp::NodeKind solid_kind = (code == OMP_ELEM_TETRA_4_P) ? omp::NodeKind::XyzP : omp::NodeKind::Xyz;
        for (int i = 0; i < nnodes; i++) {
            if (code == OMP_ELEM_HEXA_ANCF_3843)
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), slope[i][0], slope[i][1], slope[i][2]);
            else if (code == OMP_ELEM_TETRA_4_P) {
                auto np = chrono_types::make_shared<ChNodeFEAxyzP>(P(i));
                np->SetFieldVal(M(5, 0));
                nd[i] = np;
            } else
                nd[i] = chrono_types::make_shared<ChNodeFEAxyz>(P(i));
            add_node(nd[i], i, solid_kind);
        }
        auto cmat = chrono_types::make_shared<ChContinuumElastic>(M(0), M(1), M(2));
        cmat->SetRayleighDampingBeta(M(3));
        cmat->SetRayleighDampingAlpha(M(9, 0.0));
        auto hmat = chrono_types::make_shared<ChMaterialHexaANCF>(M(2), M(0), M(1));
        std::shared_ptr<ChContinuumPoisson3D> pmat;
        if (code == OMP_ELEM_TETRA_4_P) {
            if (M(0) > 0.5) {
                auto em = chrono_types::make_shared<ChContinuumElectrostatics>();
                em->SetPermittivity(M(4, 8.854e-12));
                pmat = em;
            } else {
                auto th = chrono_types::make_shared<ChContinuumThermal>();
                th->SetThermalConductivity(M(1, 45));
                th->SetSpecificHeatCapacity(M(3, 460));
                th->SetDensity(M(2, 7800));
                pmat = th;
            }
        }
        auto X = [&](int e, int k) { return std::static_pointer_cast<ChNodeFEAxyz>(nd[C(e, k)]); };
        for (int e = 0; e < nelem; e++) {
            std::shared_ptr<ChElementBase> el;
            switch (code) {
                case OMP_ELEM_TETRA_4: {
                    auto x = chrono_types::make_shared<ChElementTetraCorot_4>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case OMP_ELEM_TETRA_10: {
                    auto x = chrono_types::make_shared<ChElementTetraCorot_10>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7), X(e, 8), X(e, 9));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case OMP_ELEM_HEXA_8: {
                    auto x = chrono_types::make_shared<ChElementHexaCorot_8>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case OMP_ELEM_HEXA_20: {
                    auto x = chrono_types::make_shared<ChElementHexaCorot_20>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7), X(e, 8), X(e, 9), X(e, 10), X(e, 11), X(e, 12), X(e, 13),
                                X(e, 14), X(e, 15), X(e, 16), X(e, 17), X(e, 18), X(e, 19));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case OMP_ELEM_HEXA_ANCF_3813:
                case OMP_ELEM_HEXA_ANCF_3813_9: {
                    ChVector3d dims((P(C(e, 1)) - P(C(e, 0))).Length(), (P(C(e, 3)) - P(C(e, 0))).Length(), (P(C(e, 4)) - P(C(e, 0))).Length());
                    if (code == OMP_ELEM_HEXA_ANCF_3813) {
                        auto x = chrono_types::make_shared<ChElementHexaANCF_3813>();
                        x->SetInertFlexVec(dims);
                        x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7));
                        x->SetMaterial(cmat);
                        x->SetElemNum(e);
                        x->SetMooneyRivlin(false);
                        ChVectorN<double, 9> stock;
                        stock.setZero();
                        x->SetStockAlpha(stock(0), stock(1), stock(2), stock(3), stock(4), stock(5), stock(6), stock(7), stock(8));
                        el = x;
                    } else {
                        auto curv = chrono_types::make_shared<ChNodeFEAcurv>(VNULL, VNULL, VNULL);
                        curv->SetMass(0);
                        m->AddNode(curv);
                        auto x = chrono_types::make_shared<ChElementHexaANCF_3813_9>();
                        x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7), curv);
                        x->SetDimensions(dims);
                        x->SetMaterial(cmat);
                        x->SetAlphaDamp(M(3));
                        int plast = (int)M(4, 0);
                        if (plast > 0) {
                            // finite-strain elastoplasticity (Hencky strain): J2 (metals), Drucker-Prager
                            // or Drucker-Prager-Cap (soils), as in demo_FEA_hexaANCF_3813_9
                            ChMatrixNM<double, 9, 8> ccp;
                            ccp.setZero();
                            for (int k = 0; k < 8; k++) {
                                ccp(0, k) = 1;
                                ccp(4, k) = 1;
                                ccp(8, k) = 1;
                            }
                            x->SetStrainFormulation(ChElementHexaANCF_3813_9::StrainFormulation::Hencky);
                            x->SetPlasticityFormulation(plast == 1   ? ChElementHexaANCF_3813_9::PlasticityFormulation::J2
                                                        : plast == 2 ? ChElementHexaANCF_3813_9::PlasticityFormulation::DruckerPrager
                                                                     : ChElementHexaANCF_3813_9::PlasticityFormulation::DruckerPrager_Cap);
                            x->SetPlasticity(true);
                            x->SetYieldStress(M(5, 2e5));
                            x->SetHardeningSlope(M(6, 0.0));
                            x->SetCCPInitial(ccp);
                            if (plast >= 2) {
                                const double phi = M(7, 10.0);
                                x->SetFriction(phi);
                                x->SetDilatancy(M(8, 0.0));
                                x->SetDPIterationNo(50);
                                x->SetDPYieldTol(1e-8);
                                // cone match of the Drucker-Prager yield stress: 1 tension, 2 compression, 3 shear
                                const int dp_type = (int)M(10, 3);
                                x->SetDPType(dp_type);
                                if (plast == 3) {
                                    // Cap: ratio beta (0: 0.5 tan(phi)), and the hardening table. The table gives the hydrostatic
                                    // compression strength p_b versus the plastic volumetric compaction; the element's cap
                                    // (p - p_t + a)^2 / beta^2 + J2 / eta^2 = a^2 reaches p = -p_b on the pressure axis for
                                    // a = (p_b + p_t) / (1 + beta), with the apex pressure p_t = xi c / eta of the cone.
                                    const double tphi = std::tan(phi * CH_DEG_TO_RAD);
                                    const double eta = std::max(tphi / std::sqrt(3.0), 1e-6);
                                    const double xi = dp_type == 1 ? (1.0 + tphi / 3.0) / std::sqrt(3.0) : dp_type == 2 ? (1.0 - tphi / 3.0) / std::sqrt(3.0) : 1.0 / std::sqrt(3.0);
                                    const double cap_beta = M(11, 0.0) > 0.0 ? M(11, 0.0) : 0.5 * tphi;
                                    const double p_apex = xi * M(5, 2e5) / eta;
                                    const int n_tab = (int)M(12, 0.0);
                                    if (n_tab < 2)
                                        throw std::runtime_error("Drucker-Prager cap needs a hardening table with at least two points");
                                    ChVectorDynamic<double> tab_alpha(n_tab), tab_a(n_tab);
                                    for (int k = 0; k < n_tab; k++) {
                                        tab_alpha(k) = M(13 + 2 * k);
                                        tab_a(k) = (M(14 + 2 * k) + p_apex) / (1.0 + cap_beta);
                                    }
                                    x->SetDPCapBeta(cap_beta);
                                    x->SetDPVector1(tab_alpha);
                                    x->SetDPVector2(tab_a);
                                    x->SetDPVectorSize(n_tab);
                                }
                            }
                        }
                        el = x;
                    }
                    break;
                }
                case OMP_ELEM_HEXA_ANCF_3843: {
                    auto x = chrono_types::make_shared<ChElementHexaANCF_3843>();
                    auto g = [&](int k) { return std::static_pointer_cast<ChNodeFEAxyzDDD>(nd[C(e, k)]); };
                    x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                    // mean length of the four parallel edges along each element axis
                    auto len = [&](int a, int b, int c, int d, int f, int g2, int h, int i2) {
                        return 0.25 * ((P(C(e, b)) - P(C(e, a))).Length() + (P(C(e, d)) - P(C(e, c))).Length() + (P(C(e, g2)) - P(C(e, f))).Length() + (P(C(e, i2)) - P(C(e, h))).Length());
                    };
                    x->SetDimensions(len(0, 1, 3, 2, 4, 5, 7, 6), len(0, 3, 1, 2, 4, 7, 5, 6), len(0, 4, 1, 5, 2, 6, 3, 7));
                    x->SetMaterial(hmat);
                    x->SetAlphaDamp(M(3));
                    el = x;
                    break;
                }
                case OMP_ELEM_TETRA_4_P: {
                    auto x = chrono_types::make_shared<ChElementTetraCorot_4_P>();
                    auto g = [&](int k) { return std::static_pointer_cast<ChNodeFEAxyzP>(nd[C(e, k)]); };
                    x->SetNodes(g(0), g(1), g(2), g(3));
                    x->SetMaterial(pmat);
                    el = x;
                    break;
                }
            }
            m->AddElement(el);
            part.elems.push_back(el);
        }
    } else {
        throw std::runtime_error("unknown element code " + std::to_string(code));
    }
    s->parts.push_back(part);
    *part_id = (int)s->parts.size() - 1;
    return (int)s->nodes.size() - *first_node;
    OMP_CATCH(-1)
}

int omp_fe_contact(OmpSys* s, int mesh, int type, double radius, double friction, double young) {
    return omp_fe_contact_e(s, mesh, type, radius, friction, young, 0.2, 0.0, 0.0);
}

int omp_fe_contact_e(OmpSys* s, int mesh, int type, double radius, double friction, double young, double restitution,
                     double rolling, double spinning) {
    OMP_TRY
    auto m = GetMesh(s, mesh);
    auto mat = s->Mat(friction, restitution, young, rolling, spinning);
    if (type == 0) {
        auto c = chrono_types::make_shared<ChContactSurfaceNodeCloud>(mat);
        c->AddAllNodes(*m, radius);
        m->AddContactSurface(c);
    } else if (type == 2) {
        // beams / cables: swept-sphere segments (ChContactSurfaceSegmentSet)
        auto c = chrono_types::make_shared<ChContactSurfaceSegmentSet>(mat);
        c->AddAllSegments(*m, radius);
        m->AddContactSurface(c);
    } else {
        auto c = chrono_types::make_shared<ChContactSurfaceMesh>(mat);
        c->AddFacesFromBoundary(*m, radius);
        m->AddContactSurface(c);
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_contact(OmpSys* s, int solid, int type, double radius, double friction, double young, double restitution,
                   double rolling, double spinning) {
    OMP_TRY
    if (solid < 0 || solid >= (int)s->mp.size())
        throw std::runtime_error("bad multiphysics part");
    auto& m = s->mp[solid];
    if (!m.df)
        throw std::runtime_error("contact needs a deforming multiphysics part (thermo-elastic, St. Venant or Neo-Hookean)");
    auto mat = s->Mat(friction, restitution, young, rolling, spinning);
    // lumped (row-sum) mass for parts in contact: the SMC contact forces are explicit, and the consistent mass
    // matrices of the linear tetrahedra / hexahedra have modes with 1/5 / 1/27 of the nodal mass, whose explicit
    // penalty response diverges at the usual steps (the corotational elements lump their mass as well)
    if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(m.model))
        md->SetLumpedMass(true);
    else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(m.model))
        mt->SetLumpedMass(true);
    // contact surfaces of ChFEModel parts live in a helper ChMesh (as in demo_FEA_multiphysics_contacts)
    auto holder = chrono_types::make_shared<ChMesh>();
    holder->SetName("omp_mp_contact_" + std::to_string(solid));
    s->sys.Add(holder);
    if (type == 0) {
        auto c = chrono_types::make_shared<ChContactSurfaceNodeCloud>(mat);
        c->AddAllNodes(m.df, radius);
        holder->AddContactSurface(c);
    } else {
        auto c = chrono_types::make_shared<ChContactSurfaceMesh>(mat);
        c->AddFacesFromBoundary(m.model, radius);
        holder->AddContactSurface(c);
    }
    if (auto ast = AdaptState(s)) {
        double& r = ast->mp_contact_radius[solid];
        r = std::max(r, std::max(0.0, radius));
    }
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

namespace {
// evaluates the internal forces of an element at the current state, which refreshes the stresses some
// elements cache (BST, Reissner shells, IGA beams): after a static solve the last evaluation was before
// the final state update
void RefreshInternalForces(const std::shared_ptr<ChElementBase>& e) {
    ChVectorDynamic<> Fi(e->GetNumCoordsPosLevel());  // force vector size (6 per rotational node)
    Fi.setZero();
    e->ComputeInternalForces(Fi);
}
}  // namespace

namespace omp {

// Linear static analyses (omp_static without nonlinear) solve K(x0)·Δ = f once with the tangent stiffness of the
// state x0 before the solve. The element forces read afterwards at the displaced state x1 are the corotational
// (geometrically nonlinear) ones, which do not balance that linear solution: the reactions are off by about
// rotation × load. While s->lin.on, the read-outs of element forces (reaction monitors, section resultants)
// evaluate `eval` (n values) as the linear force f(x0) + K(x0)·Δ, Δ = x1 − x0, by central difference about x0:
//   out = f(x0) + [f(x0 + ε·Δ) − f(x0 − ε·Δ)] / (2ε).
// Rotational nodes and bodies are interpolated on SO(3) via q0 * exp(e * dtheta), aligned in sign.
void LinearEval(OmpSys* s, int n, double* out, const std::function<void(double*)>& eval) {
    if (!s->lin.on) {
        eval(out);
        return;
    }
    auto& L = s->lin;
    const double eps = 1e-3;
    const Eigen::Index nx = L.x0.size();
    struct RotDof {
        Eigen::Index off;
        ChQuaternion<> q0;
        ChVector3d dth;
    };
    std::vector<RotDof> rots;
    auto push_rot = [&](Eigen::Index o) {
        if (o + 4 > nx)
            return;
        ChQuaternion<> q0(L.x0(o), L.x0(o + 1), L.x0(o + 2), L.x0(o + 3));
        ChQuaternion<> q1(L.x1(o), L.x1(o + 1), L.x1(o + 2), L.x1(o + 3));
        if (q0.e0() * q1.e0() + q0.e1() * q1.e1() + q0.e2() * q1.e2() + q0.e3() * q1.e3() < 0)
            q1 = -q1;
        ChVector3d dth = (q0.GetConjugate() * q1).GetRotVec();
        rots.push_back({o, q0, dth});
    };
    for (auto& nb : s->nodes)
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
            if (!nr->IsFixed())
                push_rot((Eigen::Index)nr->NodeGetOffsetPosLevel() + 3);
    for (auto& b : s->bodies)
        if (b && !b->IsFixed())
            push_rot((Eigen::Index)b->GetOffset_x() + 3);
    auto at = [&](double e, std::vector<double>& f) {
        ChVectorDynamic<double> xe(nx);
        for (Eigen::Index i = 0; i < nx; i++)
            xe(i) = L.x0(i) + e * (L.x1(i) - L.x0(i));
        for (const auto& r : rots) {
            ChQuaternion<> qinc;
            qinc.SetFromRotVec(e * r.dth);
            ChQuaternion<> qe = r.q0 * qinc;
            xe(r.off + 0) = qe.e0();
            xe(r.off + 1) = qe.e1();
            xe(r.off + 2) = qe.e2();
            xe(r.off + 3) = qe.e3();
        }
        ChState xs(xe, &s->sys);
        s->sys.StateScatter(xs, L.v, L.t, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        eval(f.data());
    };
    std::vector<double> f0(n, 0.0), fp(n, 0.0), fm(n, 0.0);
    auto restore = [&]() {
        s->sys.StateScatter(L.x1, L.v, L.t, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        // some elements cache stresses of their last internal-force evaluation (BST, Reissner, IGA)
        for (auto& p : s->parts)
            for (auto& e : p.elems) {
                try {
                    RefreshInternalForces(e);
                } catch (...) {
                }
            }
    };
    try {
        at(0.0, f0);
        at(eps, fp);
        at(-eps, fm);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    for (int i = 0; i < n; i++)
        out[i] = f0[i] + (fp[i] - fm[i]) / (2 * eps);
}

MpMaterialStiffnessOnly::MpMaterialStiffnessOnly(OmpSys* s) {
    for (auto& m : s->mp) {
        if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(m.model)) {
            deform.emplace_back(md, md->UsingGeometricStiffness());
            md->SetGeometricStiffness(false);
        } else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(m.model)) {
            thermo.emplace_back(mt, mt->UsingGeometricStiffness());
            mt->SetGeometricStiffness(false);
        }
    }
}

MpMaterialStiffnessOnly::~MpMaterialStiffnessOnly() {
    for (auto& d : deform)
        d.first->SetGeometricStiffness(d.second);
    for (auto& t : thermo)
        t.first->SetGeometricStiffness(t.second);
}

// After a linear static solve (s->lin.on): K_geo(x0)·Δe for each element of `els` of a multiphysics deformation /
// thermo-deformation part, in the layout of MpElementLoads (empty vectors otherwise), with K_geo the geometric
// (initial stress) stiffness at x0 and Δe the element's displacement increment x1 − x0. LinearEval differentiates the
// element loads, so it applies the complete tangent K(x0) = K_mat + K_geo, while the linear solve used K_mat only
// (MpMaterialStiffnessOnly): adding this to its result gives the element loads Fi(x0) − K_mat·Δ that balance the
// linear solution. Zero at a stress-free x0 (thermal eigenstress free), so the read-outs are unchanged there.
void MpGeometricLoads(OmpSys* s,
                      MpSolid& ms,
                      const std::vector<std::shared_ptr<ChFieldElement>>& els,
                      std::vector<ChVectorDynamic<>>& out) {
    out.assign(els.size(), ChVectorDynamic<>());
    auto& L = s->lin;
    auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
    auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    if (!L.on || !ms.df || (!md && !mt) || els.empty())
        return;
    const Eigen::Index nx = L.x0.size();
    const bool geo_before = md ? md->UsingGeometricStiffness() : mt->UsingGeometricStiffness();
    auto tangent = [&](const std::shared_ptr<ChFieldElement>& el, bool geometric, ChMatrixDynamic<>& K) {
        const int nn = (int)el->GetNumNodes();
        const int nc = (mt ? 4 : 3) * nn;
        K.setZero(nc, nc);
        if (md) {
            md->SetGeometricStiffness(geometric);
            md->ElementComputeKRMmatrices(el, md->ElementData(el), K, 1, 0, 0);
        } else {
            mt->SetGeometricStiffness(geometric);
            mt->ElementComputeKRMmatrices(el, mt->ElementData(el), K, 1, 0, 0);
        }
    };
    auto restore = [&]() {
        if (md)
            md->SetGeometricStiffness(geo_before);
        else
            mt->SetGeometricStiffness(geo_before);
        s->sys.StateScatter(L.x1, L.v, L.t, UpdateFlags::UPDATE_ALL_NO_VISUAL);
    };
    try {
        s->sys.StateScatter(L.x0, L.v, L.t, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        ChMatrixDynamic<> K_full, K_mat;
        for (size_t e = 0; e < els.size(); e++) {
            const auto& el = els[e];
            const int nn = (int)el->GetNumNodes();
            const int off = mt ? nn : 0;  // temperatures first in thermo-deformation element vectors
            ChVectorDynamic<> d;
            d.setZero((mt ? 4 : 3) * nn);
            for (int k = 0; k < nn; k++) {
                auto& nd = ms.df->NodeData(el->GetNode((unsigned int)k));
                if (nd.IsFixed())
                    continue;
                const Eigen::Index o = (Eigen::Index)nd.DataGetOffsetPosLevel();
                if (o + 3 > nx || o + 3 > L.x1.size())
                    continue;
                for (int c = 0; c < 3; c++)
                    d(off + 3 * k + c) = L.x1(o + c) - L.x0(o + c);
            }
            tangent(el, true, K_full);
            tangent(el, false, K_mat);
            out[e] = (K_full - K_mat) * d;
        }
    } catch (...) {
        restore();
        throw;
    }
    restore();
}

// nodal loads Fi of one multiphysics element: [temperature of every node | displacement of every node (3 each)]
// for thermo-elastic parts, only the temperatures (thermal) or only the displacements (elastic) otherwise
bool MpElementLoads(MpSolid& ms, const std::shared_ptr<ChFieldElement>& el, ChVectorDynamic<>& Fi) {
    if (auto m = std::dynamic_pointer_cast<ChFEModelThermal>(ms.model)) {
        m->ElementComputeInternalLoads(el, m->ElementData(el), Fi);
        return true;
    }
    if (auto m = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        m->ElementComputeInternalLoads(el, m->ElementData(el), Fi);
        return true;
    }
    if (auto m = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        m->ElementComputeInternalLoads(el, m->ElementData(el), Fi);
        return true;
    }
    return false;
}

MpSolid& GetMp(OmpSys* s, int id) {
    if (id < 0 || id >= (int)s->mp.size())
        throw std::runtime_error("invalid multiphysics part id");
    return s->mp[id];
}

}  // namespace omp

extern "C" {

// part >= 0: an FE part (s->parts); part < 0: the multiphysics solid −part − 1
int omp_fe_part_stress_kind(OmpSys* s, int part, int what, double* out, int max) {
    if (!out || max <= 0)
        return 0;
    int ne = 0;
    switch (what) {
        case 0:
            ne = omp_fe_part_stress_all(s, part, max, nullptr, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            break;
        case 1:
            ne = omp_fe_part_stress_all(s, part, max, nullptr, nullptr, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            break;
        case 2:
            ne = omp_fe_part_stress_all(s, part, max, nullptr, nullptr, nullptr, out, nullptr, nullptr, nullptr, nullptr, nullptr);
            break;
        case 3:
            ne = omp_fe_part_stress_all(s, part, max, nullptr, nullptr, nullptr, nullptr, nullptr, out, nullptr, nullptr, nullptr);
            break;
        default:
            return 0;
    }
    return std::min(ne, max);
}

int omp_fe_part_stress(OmpSys* s, int part, double* out, int max) {
    return omp_fe_part_stress_kind(s, part, 0, out, max);
}

// Section resultants of a line part, each as the signed value of largest magnitude over the
// elements: N, Vy, Vz, T, My, Mz (beams at both ends and the middle of every element; cables;
// bars and springs give N only), then the axial stress of bars (σ = N/A).
//
// After a linear static solve the resultants are those of the linear solution (LinearEval): the forces of the
// undeformed configuration, so that they balance the applied loads; at the displaced state the corotational
// frames would add a spurious axial force of (shear × rotation).
// IGA (Cosserat) beams: the Gauss-point resultants oscillate and EvaluateSectionForceTorque is not
// implemented. Section resultants are recovered by nodal equilibrium: assembled internal forces on
// control points 0..k give what the rest of the beam exerts just past point k (reduced to point k
// and expressed in its frame, x along the beam), plus the final end cut (-F_end, -T_end) at k = n-1.
// Under a linear static solve (s->lin.on), the smooth nodal force vector is linearized via LinearEval

}  // extern "C"

static void IgaSectionCutsPos(OmpSys* s,
                              const std::vector<std::shared_ptr<ChElementBeamIGA>>& igas,
                              const std::function<void(int, const ChVector3d&, const ChVector3d&, const ChVector3d&)>& on_cut) {
    if (!s || !s->sys.IsInitialized() || igas.empty())
        return;
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes;
    std::unordered_map<ChNodeFEAbase*, int> idx;
    for (auto& b : igas) {
        int nn = (int)b->GetNumNodes();
        for (int i = 0; i < nn; i++) {
            auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(b->GetNode(i));
            if (!nd)
                continue;
            if (idx.find(nd.get()) == idx.end()) {
                idx[nd.get()] = (int)nodes.size();
                nodes.push_back(nd);
            }
        }
    }
    int n = (int)nodes.size();
    if (n == 0)
        return;
    std::vector<ChVector3d> x_ref(n);
    std::vector<ChMatrix33<>> R_ref(n);
    bool have_ref = false;
    std::vector<double> ft(6 * n, 0.0);
    LinearEval(s, 6 * n, ft.data(), [&](double* out) {
        if (!have_ref) {
            for (int k = 0; k < n; k++) {
                x_ref[k] = nodes[k]->GetPos();
                R_ref[k] = nodes[k]->GetRotMat();
            }
            have_ref = true;
        }
        std::fill(out, out + 6 * n, 0.0);
        for (auto& b : igas) {
            int nn = (int)b->GetNumNodes();
            ChVectorDynamic<> Fi(6 * nn);
            Fi.setZero();
            b->ComputeInternalForces(Fi);
            for (int i = 0; i < nn; i++) {
                auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(b->GetNode(i));
                if (!nd)
                    continue;
                int id = idx[nd.get()];
                ChVector3d fi(Fi.segment(6 * i, 3));
                ChVector3d ti = nd->GetRot().Rotate(ChVector3d(Fi.segment(6 * i + 3, 3)));
                out[6 * id + 0] += fi.x();
                out[6 * id + 1] += fi.y();
                out[6 * id + 2] += fi.z();
                out[6 * id + 3] += ti.x();
                out[6 * id + 4] += ti.y();
                out[6 * id + 5] += ti.z();
            }
        }
    });
    ChVector3d Fs(0), Mo(0);
    for (int k = 0; k < n; k++) {
        ChVector3d fk(ft[6 * k + 0], ft[6 * k + 1], ft[6 * k + 2]);
        ChVector3d tk(ft[6 * k + 3], ft[6 * k + 4], ft[6 * k + 5]);
        ChVector3d fl, ml;
        if (k + 1 < n) {
            Fs += fk;
            Mo += Vcross(x_ref[k], fk) + tk;
            ChVector3d Mk = Mo - Vcross(x_ref[k], Fs);
            fl = R_ref[k].transpose() * Fs;
            ml = R_ref[k].transpose() * Mk;
        } else {
            fl = R_ref[k].transpose() * (-fk);
            ml = R_ref[k].transpose() * (-tk);
        }
        on_cut(k, x_ref[k], fl, ml);
    }
}

static void IgaSectionCuts(OmpSys* s,
                           const std::vector<std::shared_ptr<ChElementBeamIGA>>& igas,
                           const std::function<void(const ChVector3d&, const ChVector3d&)>& on_cut) {
    IgaSectionCutsPos(s, igas, [&](int, const ChVector3d&, const ChVector3d& fl, const ChVector3d& ml) { on_cut(fl, ml); });
}

extern "C" {

int omp_fe_part_section(OmpSys* s, int part, double out[7]) {
    for (int k = 0; k < 7; k++)
        out[k] = 0;
    if (part < 0 || part >= (int)s->parts.size())
        return 0;
    auto put = [&](int k, double v) {
        if (std::abs(v) > std::abs(out[k]))
            out[k] = v;
    };
    std::vector<std::shared_ptr<ChElementBar>> bars;
    std::vector<std::shared_ptr<ChElementSpring>> springs;
    std::vector<std::shared_ptr<ChElementBeamIGA>> igas;
    std::vector<std::shared_ptr<ChElementBase>> ancfs;
    std::vector<std::shared_ptr<ChElementBeam>> beams;
    try {
        for (auto& e : s->parts[part].elems) {
            if (auto bar = std::dynamic_pointer_cast<ChElementBar>(e))
                bars.push_back(bar);
            else if (auto sp = std::dynamic_pointer_cast<ChElementSpring>(e))
                springs.push_back(sp);
            else if (auto iga = std::dynamic_pointer_cast<ChElementBeamIGA>(e))
                igas.push_back(iga);
            else if (std::dynamic_pointer_cast<ChElementBeamANCF_3243>(e) || std::dynamic_pointer_cast<ChElementBeamANCF_3333>(e))
                ancfs.push_back(e);
            else if (auto bm = std::dynamic_pointer_cast<ChElementBeam>(e))
                beams.push_back(bm);
        }
        if (!bars.empty()) {
            std::vector<double> buf(2 * bars.size(), 0.0);
            LinearEval(s, (int)buf.size(), buf.data(), [&](double* res) {
                for (size_t i = 0; i < bars.size(); i++) {
                    double sg = bars[i]->GetStress();
                    res[2 * i + 0] = sg * bars[i]->GetArea();
                    res[2 * i + 1] = sg;
                }
            });
            for (size_t i = 0; i < bars.size(); i++) {
                put(0, buf[2 * i + 0]);
                put(6, buf[2 * i + 1]);
            }
        }
        if (!springs.empty()) {
            std::vector<double> buf(springs.size(), 0.0);
            LinearEval(s, (int)buf.size(), buf.data(), [&](double* res) {
                for (size_t i = 0; i < springs.size(); i++)
                    res[i] = springs[i]->GetCurrentForce();
            });
            for (double v : buf)
                put(0, v);
        }
        if (!beams.empty()) {
            std::vector<double> buf(18 * beams.size(), 0.0);
            LinearEval(s, (int)buf.size(), buf.data(), [&](double* res) {
                const double etas[3] = {-1.0, 0.0, 1.0};
                for (size_t i = 0; i < beams.size(); i++) {
                    for (int j = 0; j < 3; j++) {
                        ChVector3d F(0), M(0);
                        beams[i]->EvaluateSectionForceTorque(etas[j], F, M);
                        size_t o = 18 * i + 6 * j;
                        res[o + 0] = F.x();
                        res[o + 1] = F.y();
                        res[o + 2] = F.z();
                        res[o + 3] = M.x();
                        res[o + 4] = M.y();
                        res[o + 5] = M.z();
                    }
                }
            });
            for (size_t i = 0; i < 3 * beams.size(); i++) {
                for (int k = 0; k < 6; k++)
                    put(k, buf[6 * i + k]);
            }
        }
        if (!igas.empty()) {
            IgaSectionCuts(s, igas, [&](const ChVector3d& fl, const ChVector3d& ml) {
                put(0, fl.x());
                put(1, fl.y());
                put(2, fl.z());
                put(3, ml.x());
                put(4, ml.y());
                put(5, ml.z());
            });
        }
        if (!ancfs.empty()) {
            // ANCF beams (EvaluateSectionForceTorque returns zeros): the same equilibrium recovery, cut at the
            // element boundaries (just past the shared node; the first cut just past the free end node).
            std::vector<std::shared_ptr<ChNodeFEAbase>> nodes;
            std::unordered_map<ChNodeFEAbase*, int> idx;
            for (auto& el : ancfs) {
                for (unsigned int k = 0; k < el->GetNumNodes(); k++) {
                    auto nb = el->GetNode(k);
                    if (idx.find(nb.get()) == idx.end()) {
                        idx[nb.get()] = (int)nodes.size();
                        nodes.push_back(nb);
                    }
                }
            }
            auto slopes = [](const std::shared_ptr<ChNodeFEAbase>& nb, std::vector<ChVector3d>& g) {
                g.clear();
                if (auto n3 = std::dynamic_pointer_cast<ChNodeFEAxyzDDD>(nb))
                    g = {n3->GetSlope1(), n3->GetSlope2(), n3->GetSlope3()};
                else if (auto n2 = std::dynamic_pointer_cast<ChNodeFEAxyzDD>(nb))
                    g = {n2->GetSlope1(), n2->GetSlope2()};
            };
            auto posof = [](const std::shared_ptr<ChNodeFEAbase>& nb) { return std::static_pointer_cast<ChNodeFEAxyz>(nb)->GetPos(); };
            auto frame = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
                std::vector<ChVector3d> g;
                slopes(nb, g);
                ChVector3d x, y;
                if (g.size() == 3) {
                    x = g[0];
                    y = g[1];
                } else {
                    x = Vcross(g[0], g[1]);
                    y = g[0];
                }
                x.Normalize();
                y = (y - x * Vdot(x, y)).GetNormalized();
                ChMatrix33<> R;
                R.SetFromDirectionAxes(x, y, Vcross(x, y));
                return R;
            };
            int n = (int)nodes.size();
            std::vector<ChVector3d> x_ref(n);
            std::vector<ChMatrix33<>> R_ref(n);
            bool have_ref = false;
            std::vector<double> ft(6 * n, 0.0);
            LinearEval(s, 6 * n, ft.data(), [&](double* res) {
                if (!have_ref) {
                    for (int k = 0; k < n; k++) {
                        x_ref[k] = posof(nodes[k]);
                        R_ref[k] = frame(nodes[k]);
                    }
                    have_ref = true;
                }
                std::fill(res, res + 6 * n, 0.0);
                std::vector<ChVector3d> g;
                for (auto& el : ancfs) {
                    ChVectorDynamic<> Fi(el->GetNumCoordsPosLevel());
                    Fi.setZero();
                    el->ComputeInternalForces(Fi);
                    int off = 0;
                    for (unsigned int k = 0; k < el->GetNumNodes(); k++) {
                        auto nb = el->GetNode(k);
                        int id = idx[nb.get()];
                        ChVector3d fi(Fi.segment(off, 3));
                        ChVector3d mi(0);
                        slopes(nb, g);
                        for (size_t j = 0; j < g.size(); j++)
                            mi += Vcross(g[j], ChVector3d(Fi.segment(off + 3 + 3 * (int)j, 3)));
                        res[6 * id + 0] += fi.x();
                        res[6 * id + 1] += fi.y();
                        res[6 * id + 2] += fi.z();
                        res[6 * id + 3] += mi.x();
                        res[6 * id + 4] += mi.y();
                        res[6 * id + 5] += mi.z();
                        off += (int)el->GetNodeNumCoordsPosLevel(k);
                    }
                }
            });
            ChVector3d Fs(0), Mo(0);
            std::set<ChNodeFEAbase*> left;
            auto add = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
                if (!left.insert(nb.get()).second)
                    return;
                int id = idx[nb.get()];
                ChVector3d fk(ft[6 * id + 0], ft[6 * id + 1], ft[6 * id + 2]);
                ChVector3d mk(ft[6 * id + 3], ft[6 * id + 4], ft[6 * id + 5]);
                Fs += fk;
                Mo += Vcross(x_ref[id], fk) + mk;
            };
            auto cut = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
                int id = idx[nb.get()];
                ChVector3d Mk = Mo - Vcross(x_ref[id], Fs);
                ChVector3d fl = R_ref[id].transpose() * Fs, ml = R_ref[id].transpose() * Mk;
                put(0, fl.x());
                put(1, fl.y());
                put(2, fl.z());
                put(3, ml.x());
                put(4, ml.y());
                put(5, ml.z());
            };
            auto shares = [](const std::shared_ptr<ChElementBase>& a, ChNodeFEAbase* nd) {
                for (unsigned int k = 0; k < a->GetNumNodes(); k++)
                    if (a->GetNode(k).get() == nd)
                        return true;
                return false;
            };
            auto e0 = ancfs[0];
            auto start = e0->GetNode(0);
            if (ancfs.size() > 1 && shares(ancfs[1], start.get()))
                start = e0->GetNode(1);
            add(start);
            cut(start);
            for (size_t e = 0; e + 1 < ancfs.size(); e++) {
                for (unsigned int k = 0; k < ancfs[e]->GetNumNodes(); k++)
                    add(ancfs[e]->GetNode(k));
                for (unsigned int k = 0; k < 2; k++)
                    if (shares(ancfs[e + 1], ancfs[e]->GetNode(k).get()))
                        cut(ancfs[e]->GetNode(k));
            }
            auto elast = ancfs.back();
            auto end = elast->GetNode(1);
            if (ancfs.size() > 1 && shares(ancfs[ancfs.size() - 2], end.get()))
                end = elast->GetNode(0);
            int eid = idx[end.get()];
            ChVector3d fend(ft[6 * eid + 0], ft[6 * eid + 1], ft[6 * eid + 2]);
            ChVector3d mend(ft[6 * eid + 3], ft[6 * eid + 4], ft[6 * eid + 5]);
            ChVector3d fl = R_ref[eid].transpose() * (-fend), ml = R_ref[eid].transpose() * (-mend);
            put(0, fl.x());
            put(1, fl.y());
            put(2, fl.z());
            put(3, ml.x());
            put(4, ml.y());
            put(5, ml.z());
        }
    } catch (...) {
    }
    return 7;
}

int omp_part_count(OmpSys* s) {
    return s ? (int)s->parts.size() : 0;
}

// velocity (0-2) and acceleration (3-5) of an FEA node, absolute frame (zeros for scalar nodes)
void omp_node_kin(OmpSys* s, int node, double out[6]) {
    if (!out)
        return;
    for (int k = 0; k < 6; k++)
        out[k] = 0;
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (node < 0 || node >= (int)s->nodes.size())
            return;
        auto& nb = s->nodes[node];
        ChVector3d v(0), a(0);
        switch (s->NodeKindOf(node)) {
            case omp::NodeKind::XyzRot: {
                auto* nr = static_cast<ChNodeFEAxyzrot*>(nb.get());
                v = nr->GetPosDt();
                a = nr->GetPosDt2();
                break;
            }
            case omp::NodeKind::Xyz: {
                auto* nx = static_cast<ChNodeFEAxyz*>(nb.get());
                v = nx->GetPosDt();
                a = nx->GetPosDt2();
                break;
            }
            default:
                break;
        }
        out[0] = v.x();
        out[1] = v.y();
        out[2] = v.z();
        out[3] = a.x();
        out[4] = a.y();
        out[5] = a.z();
    });
}

}  // extern "C"

namespace {

// Section geometry and moduli used to recover combined axial, biaxial-bending and torsional
// von Mises stress on a beam cross-section in its local principal frame (x along beam, y & z in section).
struct BeamSectionStressProps {
    bool is_circular = false;
    double area = 0.0;  // cross-sectional area A [m^2]
    double ry = 0.0;    // half-depth along local y [m] (extreme fiber for Mz about z)
    double rz = 0.0;    // half-depth along local z [m] (extreme fiber for My about y)
    double iy = 0.0;    // Iyy = \int z^2 dA [m^4] (bending about local y)
    double iz = 0.0;    // Izz = \int y^2 dA [m^4] (bending about local z)
    double wt = 0.0;    // torsional section modulus W_t [m^3] (tau_t = |T| / W_t)
};

// Exact Saint-Venant torsional section modulus W_t = J / (t * c_tau) [m^3] for a solid rectangular
// cross-section of side lengths wy, wz (b = max(wy, wz) >= t = min(wy, wz); Timoshenko & Goodier):
//   J     = b * t^3 * [1/3 - (64 / pi^5) * (t / b) * sum_{n=0..5} tanh((2n+1) pi b / (2t)) / (2n+1)^5]
//   c_tau = 1 - (8 / pi^2) * sum_{n=0..5} 1 / ((2n+1)^2 * cosh((2n+1) pi b / (2t)))
// Maximum torsional shear stress tau_max = |T| / W_t occurs at the midpoint of the long sides.
double RectTorsionModulus(double wy, double wz) {
    const double b = std::max(wy, wz);
    const double t = std::min(wy, wz);
    if (b <= 0.0 || t <= 0.0)
        return 0.0;
    double sum_j = 0.0;
    double sum_c = 0.0;
    const double half_pi_ratio = 0.5 * CH_PI * (b / t);
    for (int n = 0; n < 6; ++n) {
        const double m = 2.0 * n + 1.0;
        const double arg = m * half_pi_ratio;
        const double m2 = m * m;
        const double m5 = m2 * m2 * m;
        if (arg < 40.0) {
            sum_j += std::tanh(arg) / m5;
            sum_c += 1.0 / (m2 * std::cosh(arg));
        } else {
            sum_j += 1.0 / m5;
        }
    }
    const double pi2 = CH_PI * CH_PI;
    const double pi5 = pi2 * pi2 * CH_PI;
    const double j_sv = b * t * t * t * (1.0 / 3.0 - (64.0 / pi5) * (t / b) * sum_j);
    const double c_tau = 1.0 - (8.0 / pi2) * sum_c;
    return (j_sv > 0.0 && c_tau > 0.0) ? (j_sv / (t * c_tau)) : 0.0;
}

// Resolves complete section stress-recovery properties by combining stored Chrono section geometry
// (draw shape AABB + elasticity A, Iyy, Izz, J) with optional caller overrides (c, area, inertia).
BeamSectionStressProps ResolveBeamStressProps(const std::shared_ptr<ChBeamSection>& base_sec,
                                              double a_sec,
                                              double iy_sec,
                                              double iz_sec,
                                              double j_sec,
                                              double c,
                                              double area,
                                              double inertia) {
    BeamSectionStressProps p;
    double ry_sec = 0.0, rz_sec = 0.0;
    bool shape_rect = false;
    if (base_sec) {
        if (auto shape = base_sec->GetDrawShape()) {
            p.is_circular = (std::dynamic_pointer_cast<ChBeamSectionShapeCircular>(shape) != nullptr);
            shape_rect = (std::dynamic_pointer_cast<ChBeamSectionShapeRectangular>(shape) != nullptr);
            double ymin = 0.0, ymax = 0.0, zmin = 0.0, zmax = 0.0;
            shape->GetAABB(ymin, ymax, zmin, zmax);
            ry_sec = 0.5 * (ymax - ymin);
            rz_sec = 0.5 * (zmax - zmin);
        }
    }
    if (ry_sec > 0.0 && rz_sec > 0.0) {
        if (p.is_circular) {
            const double r = 0.5 * (ry_sec + rz_sec);
            if (a_sec <= 0.0)
                a_sec = CH_PI * r * r;
            if (iy_sec <= 0.0)
                iy_sec = 0.25 * CH_PI * r * r * r * r;
            if (iz_sec <= 0.0)
                iz_sec = iy_sec;
            if (j_sec <= 0.0)
                j_sec = iy_sec + iz_sec;
        } else if (shape_rect) {
            const double wy = 2.0 * ry_sec;
            const double wz = 2.0 * rz_sec;
            if (a_sec <= 0.0)
                a_sec = wy * wz;
            if (iy_sec <= 0.0)
                iy_sec = wy * wz * wz * wz / 12.0;
            if (iz_sec <= 0.0)
                iz_sec = wz * wy * wy * wy / 12.0;
        }
    }
    p.area = (area > 0.0) ? area : a_sec;
    p.ry = (c > 0.0) ? c : ry_sec;
    p.iz = (inertia > 0.0) ? inertia : iz_sec;

    if (p.is_circular) {
        // Axisymmetric circular or hollow-pipe section: ry = rz = r_outer, Iy = Iz, J = 2*I, Wt = J / r_outer.
        const bool overridden =
            (c > 0.0 && ry_sec > 0.0 && std::abs(c - ry_sec) > 1e-12 * ry_sec) ||
            (inertia > 0.0 && iz_sec > 0.0 && std::abs(inertia - iz_sec) > 1e-12 * iz_sec);
        p.rz = p.ry;
        p.iy = p.iz;
        const double j_eff = (!overridden && j_sec > 0.0) ? j_sec : (p.iy + p.iz);
        p.wt = (p.ry > 0.0 && j_eff > 0.0) ? (j_eff / p.ry) : 0.0;
    } else {
        p.rz = (rz_sec > 0.0) ? rz_sec : p.ry;
        p.iy = (iy_sec > 0.0) ? iy_sec : p.iz;
        if (shape_rect && p.ry > 0.0 && p.rz > 0.0) {
            p.wt = RectTorsionModulus(2.0 * p.ry, 2.0 * p.rz);
        } else {
            const double r_max = std::max(p.ry, p.rz);
            const double j_eff = (j_sec > 0.0) ? j_sec : (p.iy + p.iz);
            p.wt = (r_max > 0.0 && j_eff > 0.0) ? (j_eff / r_max) : 0.0;
        }
    }
    return p;
}

// Combined von Mises equivalent stress [Pa] and local normal/shear components on a beam section cut
// with local force fl = (N, Vy, Vz) [N] and local moment ml = (T, My, Mz) [N*m]:
//   sigma_n  = N / A
//   sigma_by = My * rz / Iy     (bending about local y; Iy = \int z^2 dA)
//   sigma_bz = Mz * ry / Iz     (bending about local z; Iz = \int y^2 dA)
//   Circular / pipe:   sigma_b = sqrt(sigma_by^2 + sigma_bz^2),  tau_t = |T| * r / J
//   Rectangular / box: sigma_b = |sigma_by| + |sigma_bz|,        tau_t = |T| / W_t
//   Extreme fibers:    sigma_x_pos = sigma_n + sigma_b,  sigma_x_neg = sigma_n - sigma_b
//   Combined von Mises: sigma_vM = sqrt(max(|sigma_x_pos|, |sigma_x_neg|)^2 + 3 * tau_t^2)
void BeamCutFiberStresses(const ChVector3d& fl,
                          const ChVector3d& ml,
                          const BeamSectionStressProps& p,
                          double& sx_pos,
                          double& sx_neg,
                          double& tau) {
    const double sn = (p.area > 0.0) ? (fl.x() / p.area) : 0.0;
    const double sby = (p.iy > 0.0 && p.rz > 0.0) ? (ml.y() * p.rz / p.iy) : 0.0;
    const double sbz = (p.iz > 0.0 && p.ry > 0.0) ? (ml.z() * p.ry / p.iz) : 0.0;
    const double sb = p.is_circular ? std::hypot(sby, sbz) : (std::abs(sby) + std::abs(sbz));
    sx_pos = sn + sb;
    sx_neg = sn - sb;
    tau = (p.wt > 0.0) ? (std::abs(ml.x()) / p.wt) : 0.0;
}

double BeamCutVonMises(const ChVector3d& fl, const ChVector3d& ml, const BeamSectionStressProps& p) {
    double sx_pos = 0.0, sx_neg = 0.0, tau = 0.0;
    BeamCutFiberStresses(fl, ml, p, sx_pos, sx_neg, tau);
    const double sx = std::max(std::abs(sx_pos), std::abs(sx_neg));
    return std::hypot(sx, std::sqrt(3.0) * tau);
}

// Resolves BeamSectionStressProps directly from a single beam element (zero overrides).
BeamSectionStressProps BeamPropsFromElement(const std::shared_ptr<ChElementBase>& e,
                                            double c = 0.0,
                                            double area = 0.0,
                                            double inertia = 0.0) {
    std::shared_ptr<ChBeamSection> base_sec;
    double a_sec = 0.0, iy_sec = 0.0, iz_sec = 0.0, j_sec = 0.0;
    if (auto eul = std::dynamic_pointer_cast<ChElementBeamEuler>(e)) {
        if (auto sec = eul->GetSection()) {
            base_sec = sec;
            if (auto simp = std::dynamic_pointer_cast<ChBeamSectionEulerSimple>(sec)) {
                a_sec = simp->GetArea();
                iy_sec = simp->GetIyy();
                iz_sec = simp->GetIzz();
                j_sec = simp->GetJ();
            }
        }
    } else if (auto tim = std::dynamic_pointer_cast<ChElementBeamTaperedTimoshenko>(e)) {
        if (tim->GetTaperedSection() && tim->GetTaperedSection()->GetSectionA())
            base_sec = tim->GetTaperedSection()->GetSectionA();
    } else if (auto fpm = std::dynamic_pointer_cast<ChElementBeamTaperedTimoshenkoFPM>(e)) {
        if (fpm->GetTaperedSection() && fpm->GetTaperedSection()->GetSectionA())
            base_sec = fpm->GetTaperedSection()->GetSectionA();
    } else if (auto iga = std::dynamic_pointer_cast<ChElementBeamIGA>(e)) {
        if (auto sec = iga->GetSection()) {
            base_sec = sec;
            if (auto el = std::dynamic_pointer_cast<ChElasticityCosseratSimple>(sec->GetElasticity())) {
                a_sec = el->GetArea();
                iy_sec = el->GetIyy();
                iz_sec = el->GetIzz();
                j_sec = el->GetJ();
            }
        }
    } else if (auto cab = std::dynamic_pointer_cast<ChElementCableANCF>(e)) {
        BeamSectionStressProps p;
        p.is_circular = true;
        if (auto sec = cab->GetSection()) {
            const double a = sec->GetArea();
            if (a > 0.0) {
                const double r = std::sqrt(a / CH_PI);
                p.area = (area > 0.0) ? area : a;
                p.ry = (c > 0.0) ? c : r;
                p.rz = p.ry;
                const double i0 = 0.25 * CH_PI * r * r * r * r;
                p.iz = (inertia > 0.0) ? inertia : i0;
                p.iy = p.iz;
                p.wt = (p.ry > 0.0) ? ((p.iy + p.iz) / p.ry) : 0.0;
            }
        }
        return p;
    } else if (auto b3243 = std::dynamic_pointer_cast<ChElementBeamANCF_3243>(e)) {
        const double ty = b3243->GetThicknessY();
        const double tz = b3243->GetThicknessZ();
        BeamSectionStressProps p;
        p.is_circular = false;
        p.area = (area > 0.0) ? area : (ty * tz);
        p.ry = (c > 0.0) ? c : (0.5 * ty);
        p.rz = 0.5 * tz;
        p.iy = ty * tz * tz * tz / 12.0;
        p.iz = (inertia > 0.0) ? inertia : (tz * ty * ty * ty / 12.0);
        p.wt = RectTorsionModulus(2.0 * p.ry, 2.0 * p.rz);
        return p;
    } else if (auto b3333 = std::dynamic_pointer_cast<ChElementBeamANCF_3333>(e)) {
        const double ty = b3333->GetThicknessY();
        const double tz = b3333->GetThicknessZ();
        BeamSectionStressProps p;
        p.is_circular = false;
        p.area = (area > 0.0) ? area : (ty * tz);
        p.ry = (c > 0.0) ? c : (0.5 * ty);
        p.rz = 0.5 * tz;
        p.iy = ty * tz * tz * tz / 12.0;
        p.iz = (inertia > 0.0) ? inertia : (tz * ty * ty * ty / 12.0);
        p.wt = RectTorsionModulus(2.0 * p.ry, 2.0 * p.rz);
        return p;
    }
    return ResolveBeamStressProps(base_sec, a_sec, iy_sec, iz_sec, j_sec, c, area, inertia);
}

// Nodal-equilibrium section cuts for ANCF continuum beams (ChElementBeamANCF_3243 / 3333),
// invoking on_cut(cut_pos, fl, ml) at every element boundary cut.
void AncfBeamSectionCutsPos(OmpSys* s,
                            const std::vector<std::shared_ptr<ChElementBase>>& ancfs,
                            const std::function<void(const ChVector3d&, const ChVector3d&, const ChVector3d&)>& on_cut) {
    if (ancfs.empty())
        return;
    std::vector<std::shared_ptr<ChNodeFEAbase>> nodes;
    std::unordered_map<ChNodeFEAbase*, int> idx;
    for (auto& el : ancfs) {
        for (unsigned int k = 0; k < el->GetNumNodes(); k++) {
            auto nb = el->GetNode(k);
            if (idx.find(nb.get()) == idx.end()) {
                idx[nb.get()] = (int)nodes.size();
                nodes.push_back(nb);
            }
        }
    }
    auto slopes = [](const std::shared_ptr<ChNodeFEAbase>& nb, std::vector<ChVector3d>& g) {
        g.clear();
        if (auto n3 = std::dynamic_pointer_cast<ChNodeFEAxyzDDD>(nb))
            g = {n3->GetSlope1(), n3->GetSlope2(), n3->GetSlope3()};
        else if (auto n2 = std::dynamic_pointer_cast<ChNodeFEAxyzDD>(nb))
            g = {n2->GetSlope1(), n2->GetSlope2()};
    };
    auto posof = [](const std::shared_ptr<ChNodeFEAbase>& nb) { return std::static_pointer_cast<ChNodeFEAxyz>(nb)->GetPos(); };
    auto frame = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
        std::vector<ChVector3d> g;
        slopes(nb, g);
        ChVector3d x, y;
        if (g.size() == 3) {
            x = g[0];
            y = g[1];
        } else {
            x = Vcross(g[0], g[1]);
            y = g[0];
        }
        x.Normalize();
        y = (y - x * Vdot(x, y)).GetNormalized();
        ChMatrix33<> R;
        R.SetFromDirectionAxes(x, y, Vcross(x, y));
        return R;
    };
    int n = (int)nodes.size();
    std::vector<ChVector3d> x_ref(n);
    std::vector<ChMatrix33<>> R_ref(n);
    bool have_ref = false;
    std::vector<double> ft(6 * n, 0.0);
    LinearEval(s, 6 * n, ft.data(), [&](double* res) {
        if (!have_ref) {
            for (int k = 0; k < n; k++) {
                x_ref[k] = posof(nodes[k]);
                R_ref[k] = frame(nodes[k]);
            }
            have_ref = true;
        }
        std::fill(res, res + 6 * n, 0.0);
        std::vector<ChVector3d> g;
        for (auto& el : ancfs) {
            ChVectorDynamic<> Fi(el->GetNumCoordsPosLevel());
            Fi.setZero();
            el->ComputeInternalForces(Fi);
            int off = 0;
            for (unsigned int k = 0; k < el->GetNumNodes(); k++) {
                auto nb = el->GetNode(k);
                int id = idx[nb.get()];
                ChVector3d fi(Fi.segment(off, 3));
                ChVector3d mi(0);
                slopes(nb, g);
                for (size_t j = 0; j < g.size(); j++)
                    mi += Vcross(g[j], ChVector3d(Fi.segment(off + 3 + 3 * (int)j, 3)));
                res[6 * id + 0] += fi.x();
                res[6 * id + 1] += fi.y();
                res[6 * id + 2] += fi.z();
                res[6 * id + 3] += mi.x();
                res[6 * id + 4] += mi.y();
                res[6 * id + 5] += mi.z();
                off += (int)el->GetNodeNumCoordsPosLevel(k);
            }
        }
    });
    ChVector3d Fs(0), Mo(0);
    std::set<ChNodeFEAbase*> left;
    auto add = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
        if (!left.insert(nb.get()).second)
            return;
        int id = idx[nb.get()];
        ChVector3d fk(ft[6 * id + 0], ft[6 * id + 1], ft[6 * id + 2]);
        ChVector3d mk(ft[6 * id + 3], ft[6 * id + 4], ft[6 * id + 5]);
        Fs += fk;
        Mo += Vcross(x_ref[id], fk) + mk;
    };
    auto cut = [&](const std::shared_ptr<ChNodeFEAbase>& nb) {
        int id = idx[nb.get()];
        ChVector3d Mk = Mo - Vcross(x_ref[id], Fs);
        ChVector3d fl = R_ref[id].transpose() * Fs, ml = R_ref[id].transpose() * Mk;
        on_cut(x_ref[id], fl, ml);
    };
    auto shares = [](const std::shared_ptr<ChElementBase>& a, ChNodeFEAbase* nd) {
        for (unsigned int k = 0; k < a->GetNumNodes(); k++)
            if (a->GetNode(k).get() == nd)
                return true;
        return false;
    };
    auto e0 = ancfs[0];
    auto start = e0->GetNode(0);
    if (ancfs.size() > 1 && shares(ancfs[1], start.get()))
        start = e0->GetNode(1);
    add(start);
    cut(start);
    for (size_t e = 0; e + 1 < ancfs.size(); e++) {
        for (unsigned int k = 0; k < ancfs[e]->GetNumNodes(); k++)
            add(ancfs[e]->GetNode(k));
        for (unsigned int k = 0; k < 2; k++)
            if (shares(ancfs[e + 1], ancfs[e]->GetNode(k).get()))
                cut(ancfs[e]->GetNode(k));
    }
    auto elast = ancfs.back();
    auto end = elast->GetNode(1);
    if (ancfs.size() > 1 && shares(ancfs[ancfs.size() - 2], end.get()))
        end = elast->GetNode(0);
    int eid = idx[end.get()];
    ChVector3d fend(ft[6 * eid + 0], ft[6 * eid + 1], ft[6 * eid + 2]);
    ChVector3d mend(ft[6 * eid + 3], ft[6 * eid + 4], ft[6 * eid + 5]);
    on_cut(x_ref[eid], R_ref[eid].transpose() * (-fend), R_ref[eid].transpose() * (-mend));
}

// Voigt-6 Cauchy stress [sxx, syy, szz, sxy, syz, sxz] [Pa] and exact invariants via Smith (1961) / Cardano:
//   vm     = sqrt(0.5*((sxx-syy)^2 + (syy-szz)^2 + (szz-sxx)^2) + 3*(sxy^2 + syz^2 + sxz^2))
//   hydro  = (sxx + syy + szz) / 3
//   s1 >= s2 >= s3 (sorted principal stresses)
//   tresca = s1 - s3
struct VoigtInvariants {
    double vm = 0.0;
    double s1 = 0.0;
    double s3 = 0.0;
    double tresca = 0.0;
    double hydro = 0.0;
};

VoigtInvariants ComputeVoigtInvariants(const std::array<double, 6>& s) {
    const double sxx = s[0], syy = s[1], szz = s[2];
    const double sxy = s[3], syz = s[4], sxz = s[5];
    const double d1 = sxx - syy, d2 = syy - szz, d3 = szz - sxx;
    VoigtInvariants out;
    out.vm = std::sqrt(std::max(0.0, 0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (sxy * sxy + syz * syz + sxz * sxz)));
    out.hydro = (sxx + syy + szz) / 3.0;

    const double p1 = sxy * sxy + sxz * sxz + syz * syz;
    double e0, e1, e2;
    if (p1 <= 1e-30 * (sxx * sxx + syy * syy + szz * szz + 1.0)) {
        e0 = sxx;
        e1 = syy;
        e2 = szz;
    } else {
        const double q = out.hydro;
        const double dxx = sxx - q, dyy = syy - q, dzz = szz - q;
        const double p2 = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1;
        const double p = std::sqrt(std::max(0.0, p2 / 6.0));
        if (p <= 0.0 || !std::isfinite(p)) {
            e0 = e1 = e2 = q;
        } else {
            const double inv_p = 1.0 / p;
            const double b00 = dxx * inv_p, b11 = dyy * inv_p, b22 = dzz * inv_p;
            const double b01 = sxy * inv_p, b02 = sxz * inv_p, b12 = syz * inv_p;
            const double det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) +
                                 b02 * (b01 * b12 - b11 * b02);
            const double r = std::max(-1.0, std::min(1.0, 0.5 * det_b));
            const double phi = std::acos(r) / 3.0;
            e0 = q + 2.0 * p * std::cos(phi);
            e2 = q + 2.0 * p * std::cos(phi + (2.0 * CH_PI / 3.0));
            e1 = 3.0 * q - e0 - e2;
        }
    }
    if (e0 < e1)
        std::swap(e0, e1);
    if (e1 < e2)
        std::swap(e1, e2);
    if (e0 < e1)
        std::swap(e0, e1);
    out.s1 = e0;
    out.s3 = e2;
    out.tresca = e0 - e2;
    return out;
}

inline std::array<double, 6> StressTensorToVoigt(const ChStressTensor<>& st) {
    return {st.XX(), st.YY(), st.ZZ(), st.GetXY(), st.GetYZ(), st.GetXZ()};
}

inline std::array<double, 6> Mat33ToVoigt(const ChMatrix33<>& m) {
    return {m(0, 0), m(1, 1), m(2, 2), 0.5 * (m(0, 1) + m(1, 0)), 0.5 * (m(1, 2) + m(2, 1)), 0.5 * (m(0, 2) + m(2, 0))};
}

// Element centroid in global coordinates [m].
ChVector3d ElementCentroid(const std::shared_ptr<ChElementBase>& e) {
    ChVector3d sum(0, 0, 0);
    int cnt = 0;
    unsigned int nn = e->GetNumNodes();
    if (std::dynamic_pointer_cast<ChElementShellBST>(e))
        nn = std::min<unsigned int>(nn, 3);
    for (unsigned int k = 0; k < nn; ++k) {
        auto nb = e->GetNode(k);
        if (!nb)
            continue;
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
            sum += nr->GetPos();
            ++cnt;
        } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
            sum += nx->GetPos();
            ++cnt;
        } else if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(nb)) {
            sum += np->GetPos();
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / (double)cnt) : ChVector3d(0, 0, 0);
}

// Reference local orthonormal shell basis R = [e1, e2, e3] from corner nodes (0, 1, 3) of a quad ANCF shell.
ChMatrix33<> ShellRefFrameFromNodes(const ChVector3d& p0, const ChVector3d& p1, const ChVector3d& p3) {
    ChMatrix33<> R;
    R.setIdentity();
    ChVector3d a = p1 - p0;
    ChVector3d b = p3 - p0;
    ChVector3d n = Vcross(a, b);
    if (a.Length2() > 1e-24 && n.Length2() > 1e-24) {
        ChVector3d e1 = a.GetNormalized();
        ChVector3d e3 = n.GetNormalized();
        ChVector3d e2 = Vcross(e3, e1).GetNormalized();
        R.SetFromDirectionAxes(e1, e2, e3);
    }
    return R;
}

// Accumulates a sample stress tensor (and optional 3D sample location) into per-element summary.
struct ElemStressAccum {
    bool has_sample = false;
    std::array<double, 6> crit_tensor{0, 0, 0, 0, 0, 0};
    double vm = 0.0;
    double s1 = -std::numeric_limits<double>::infinity();
    double s3 = std::numeric_limits<double>::infinity();
    double tresca = 0.0;
    double hydro = 0.0;
    ChVector3d crit_pos{0, 0, 0};
    bool has_crit_pos = false;
    std::array<double, 8> shell_res{0, 0, 0, 0, 0, 0, 0, 0};

    void Push(const std::array<double, 6>& t, const ChVector3d* pos = nullptr) {
        const VoigtInvariants inv = ComputeVoigtInvariants(t);
        if (!has_sample || inv.vm > vm) {
            vm = inv.vm;
            crit_tensor = t;
            if (pos) {
                crit_pos = *pos;
                has_crit_pos = true;
            }
        }
        if (!has_sample || inv.s1 > s1)
            s1 = inv.s1;
        if (!has_sample || inv.s3 < s3)
            s3 = inv.s3;
        if (!has_sample || inv.tresca > tresca)
            tresca = inv.tresca;
        if (!has_sample || std::abs(inv.hydro) > std::abs(hydro))
            hydro = inv.hydro;
        has_sample = true;
    }

    void Finalize() {
        if (!has_sample) {
            vm = s1 = s3 = tresca = hydro = 0.0;
        }
    }
};

// Evaluates St. Venant-Kirchhoff Cauchy stress sigma = (1/detF) * F * S * F^T from deformation gradient F.
bool PushCauchyFromF(const ChMatrix33<>& F, double E_mod, double nu, ElemStressAccum& acc) {
    const double detF = F.determinant();
    if (!std::isfinite(detF) || std::abs(detF) < 1e-12)
        return false;
    ChMatrix33<> I;
    I.setIdentity();
    const ChMatrix33<> E = 0.5 * (F.transpose() * F - I);
    const double mu = E_mod / (2.0 * (1.0 + nu));
    const double lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double trE = E(0, 0) + E(1, 1) + E(2, 2);
    const ChMatrix33<> S = lam * trE * I + (2.0 * mu) * E;
    const ChMatrix33<> sig = (1.0 / detF) * (F * S * F.transpose());
    acc.Push(Mat33ToVoigt(sig));
    return true;
}

// Single-element stress tensor + shell section resultant evaluation covering ALL FE element families:
// corotational solids, ANCF solids (3813, 3813_9, 3843), shells (Reissner4, BST, ANCF 3423/3443/3833),
// non-IGA beams (Euler, Timoshenko, Timoshenko FPM, ANCF 3243/3333), ANCF cables, and bars.
void EvaluateSingleElementAll(const std::shared_ptr<ChElementBase>& e,
                              bool sys_initialized,
                              bool need_shell_res,
                              ElemStressAccum& acc) {
    // 1. Corotational solids
    if (auto t4 = std::dynamic_pointer_cast<ChElementTetraCorot_4>(e)) {
        acc.Push(StressTensorToVoigt(t4->GetStress()));
        return;
    }
    if (auto t10 = std::dynamic_pointer_cast<ChElementTetraCorot_10>(e)) {
        acc.Push(StressTensorToVoigt(t10->GetStress(0.25, 0.25, 0.25, 0.25)));
        return;
    }
    if (auto h8 = std::dynamic_pointer_cast<ChElementHexaCorot_8>(e)) {
        acc.Push(StressTensorToVoigt(h8->GetStress(0, 0, 0)));
        return;
    }
    if (auto h20 = std::dynamic_pointer_cast<ChElementHexaCorot_20>(e)) {
        acc.Push(StressTensorToVoigt(h20->GetStress(0, 0, 0)));
        return;
    }

    // 2. ANCF hexahedral solids (G5)
    if (auto h3843 = std::dynamic_pointer_cast<ChElementHexaANCF_3843>(e)) {
        if (!sys_initialized)
            return;
        ChMatrix33<> S = h3843->GetPK2Stress(0.0, 0.0, 0.0);
        acc.Push(Mat33ToVoigt(S));
        return;
    }
    if (auto h3813 = std::dynamic_pointer_cast<ChElementHexaANCF_3813>(e)) {
        if (!sys_initialized || !h3813->GetMaterial())
            return;
        const auto& d0 = h3813->GetInitialPos();
        ChMatrixNM<double, 8, 3> d;
        for (int k = 0; k < 8; ++k) {
            const ChVector3d p = h3813->GetHexahedronNode(k)->GetPos();
            d(k, 0) = p.x();
            d(k, 1) = p.y();
            d(k, 2) = p.z();
        }
        ChElementHexaANCF_3813::ShapeVector Nx, Ny, Nz;
        h3813->ShapeFunctionsDerivativeX(Nx, 0.0, 0.0, 0.0);
        h3813->ShapeFunctionsDerivativeY(Ny, 0.0, 0.0, 0.0);
        h3813->ShapeFunctionsDerivativeZ(Nz, 0.0, 0.0, 0.0);
        ChMatrix33<> J0, J;
        J0.col(0) = (Nx * d0).transpose();
        J0.col(1) = (Ny * d0).transpose();
        J0.col(2) = (Nz * d0).transpose();
        J.col(0) = (Nx * d).transpose();
        J.col(1) = (Ny * d).transpose();
        J.col(2) = (Nz * d).transpose();
        if (std::abs(J0.determinant()) < 1e-18)
            return;
        const ChMatrix33<> F = J * J0.inverse();
        PushCauchyFromF(F, h3813->GetMaterial()->GetYoungModulus(), h3813->GetMaterial()->GetPoissonRatio(), acc);
        return;
    }
    if (auto h3813_9 = std::dynamic_pointer_cast<ChElementHexaANCF_3813_9>(e)) {
        if (!sys_initialized || !h3813_9->GetMaterial())
            return;
        ChMatrixNM<double, 11, 3> d0, d;
        d0.setZero();
        d.setZero();
        for (int k = 0; k < 8; ++k) {
            auto nk = std::static_pointer_cast<ChNodeFEAxyz>(h3813_9->GetNode(k));
            const ChVector3d p0 = nk->GetX0();
            const ChVector3d p = nk->GetPos();
            d0(k, 0) = p0.x();
            d0(k, 1) = p0.y();
            d0(k, 2) = p0.z();
            d(k, 0) = p.x();
            d(k, 1) = p.y();
            d(k, 2) = p.z();
        }
        bool has_curv = false;
        if (auto curv = std::dynamic_pointer_cast<ChNodeFEAcurv>(h3813_9->GetNode(8))) {
            const ChVector3d rxx = curv->GetCurvatureXX();
            const ChVector3d ryy = curv->GetCurvatureYY();
            const ChVector3d rzz = curv->GetCurvatureZZ();
            d(8, 0) = rxx.x();
            d(8, 1) = rxx.y();
            d(8, 2) = rxx.z();
            d(9, 0) = ryy.x();
            d(9, 1) = ryy.y();
            d(9, 2) = ryy.z();
            d(10, 0) = rzz.x();
            d(10, 1) = rzz.y();
            d(10, 2) = rzz.z();
            has_curv = (rxx.Length2() + ryy.Length2() + rzz.Length2()) > 1e-24;
        }
        const double E_mod = h3813_9->GetMaterial()->GetYoungModulus();
        const double nu = h3813_9->GetMaterial()->GetPoissonRatio();
        auto eval_pt = [&](double xi, double eta, double zeta) {
            ChElementHexaANCF_3813_9::ShapeVector Nx, Ny, Nz;
            h3813_9->ShapeFunctionsDerivativeX(Nx, xi, eta, zeta);
            h3813_9->ShapeFunctionsDerivativeY(Ny, xi, eta, zeta);
            h3813_9->ShapeFunctionsDerivativeZ(Nz, xi, eta, zeta);
            ChMatrix33<> J0, J;
            J0.col(0) = (Nx * d0).transpose();
            J0.col(1) = (Ny * d0).transpose();
            J0.col(2) = (Nz * d0).transpose();
            J.col(0) = (Nx * d).transpose();
            J.col(1) = (Ny * d).transpose();
            J.col(2) = (Nz * d).transpose();
            if (std::abs(J0.determinant()) < 1e-18)
                return;
            PushCauchyFromF(J * J0.inverse(), E_mod, nu, acc);
        };
        if (has_curv) {
            constexpr double g = 0.57735026918962576451;  // 1 / sqrt(3)
            for (double xi : {-g, g})
                for (double eta : {-g, g})
                    for (double zeta : {-g, g})
                        eval_pt(xi, eta, zeta);
        } else {
            eval_pt(0.0, 0.0, 0.0);
        }
        return;
    }

    // 3. Shells (G2 + G5): resultants [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy] + top/bottom stresses
    if (auto b = std::dynamic_pointer_cast<ChElementShellBST>(e)) {
        const double t = b->GetThickness();
        if (t <= 0.0)
            return;
        RefreshInternalForces(e);
        if (need_shell_res) {
            acc.shell_res = {b->n.x(), b->n.y(), b->n.z(), b->m.x(), b->m.y(), b->m.z(), 0.0, 0.0};
        }
        for (int k = 0; k < 2; ++k) {
            const double sg = (k == 0 ? 6.0 : -6.0) / (t * t);
            acc.Push({b->n.x() / t + sg * b->m.x(), b->n.y() / t + sg * b->m.y(), 0.0, b->n.z() / t + sg * b->m.z(),
                      0.0, 0.0});
        }
        return;
    }
    if (auto r4 = std::dynamic_pointer_cast<ChElementShellReissner4>(e)) {
        const double t = r4->GetThickness();
        if (t <= 0.0)
            return;
        RefreshInternalForces(e);
        constexpr int nip = ChElementShellReissner4::NUMIP;
        std::array<double, 8> avg_res{0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < nip; ++i) {
            const auto& r = r4->stress_i[i];
            const double n11 = r(0), n22 = r(4), n12 = 0.5 * (r(1) + r(3));
            const double qx = r(2), qy = r(5);
            const double m11 = r(7), m22 = -r(9), m12 = 0.5 * (r(10) - r(6));
            avg_res[0] += n11;
            avg_res[1] += n22;
            avg_res[2] += n12;
            avg_res[3] += m11;
            avg_res[4] += m22;
            avg_res[5] += m12;
            avg_res[6] += qx;
            avg_res[7] += qy;
            for (int k = 0; k < 2; ++k) {
                const double sg = (k == 0 ? 6.0 : -6.0) / (t * t);
                acc.Push({n11 / t + sg * m11, n22 / t + sg * m22, 0.0, n12 / t + sg * m12, 0.0, 0.0});
            }
            if (std::abs(qx) + std::abs(qy) > 0.0) {
                acc.Push({n11 / t, n22 / t, 0.0, n12 / t, 1.5 * qy / t, 1.5 * qx / t});
            }
        }
        if (need_shell_res && nip > 0) {
            for (double& v : avg_res)
                v /= (double)nip;
            acc.shell_res = avg_res;
        }
        return;
    }
    if (auto s3423 = std::dynamic_pointer_cast<ChElementShellANCF_3423>(e)) {
        const double H = s3423->GetThickness();
        const size_t nl = s3423->GetNumLayers();
        if (!sys_initialized || H <= 0.0 || nl == 0)
            return;
        RefreshInternalForces(e);
        constexpr double g = 0.57735026918962576451;
        double z_acc = 0.0;
        for (size_t kl = 0; kl < nl; ++kl) {
            const double hk = s3423->GetLayer(kl).GetThickness();
            const double z_lo = 2.0 * z_acc / H - 1.0;
            const double z_hi = 2.0 * (z_acc + hk) / H - 1.0;
            const double z_phys_mid = -0.5 * H + z_acc + 0.5 * hk;
            // EvaluateSectionStrainStress returns stress in order [sxx, syy, sxy, szz, sxz, syz].
            for (double zn : {z_lo, z_hi}) {
                auto ss = s3423->EvaluateSectionStrainStress(ChVector3d(0.0, 0.0, zn), (int)kl);
                const auto& sv = ss.stress;
                acc.Push({sv(0), sv(1), sv(3), sv(2), sv(5), sv(4)});
            }
            if (need_shell_res && hk > 0.0) {
                const double w_dz = 0.5 * hk;
                for (double zg : {-g, g}) {
                    const double zn = 0.5 * (z_lo + z_hi) + 0.5 * (z_hi - z_lo) * zg;
                    const double z_phys = z_phys_mid + 0.5 * hk * zg;
                    auto ss = s3423->EvaluateSectionStrainStress(ChVector3d(0.0, 0.0, zn), (int)kl);
                    const auto& sv = ss.stress;
                    acc.shell_res[0] += w_dz * sv(0);
                    acc.shell_res[1] += w_dz * sv(1);
                    acc.shell_res[2] += w_dz * sv(2);
                    acc.shell_res[3] += w_dz * z_phys * sv(0);
                    acc.shell_res[4] += w_dz * z_phys * sv(1);
                    acc.shell_res[5] += w_dz * z_phys * sv(2);
                    acc.shell_res[6] += w_dz * sv(4);
                    acc.shell_res[7] += w_dz * sv(5);
                }
            }
            z_acc += hk;
        }
        return;
    }
    auto eval_ancf_layered_shell = [&](auto& sh) {
        const double H = sh->GetThicknessZ();
        const size_t nl = sh->GetNumLayers();
        if (!sys_initialized || H <= 0.0 || nl == 0)
            return;
        auto n0 = std::static_pointer_cast<ChNodeFEAxyz>(sh->GetNode(0));
        auto n1 = std::static_pointer_cast<ChNodeFEAxyz>(sh->GetNode(1));
        auto n3 = std::static_pointer_cast<ChNodeFEAxyz>(sh->GetNode(3));
        const ChMatrix33<> R = ShellRefFrameFromNodes(n0->GetX0(), n1->GetX0(), n3->GetX0());
        constexpr double g = 0.57735026918962576451;
        double z_acc = 0.0;
        for (size_t kl = 0; kl < nl; ++kl) {
            const double hk = sh->GetLayer(kl).GetThickness();
            const double z_phys_mid = -0.5 * H + z_acc + 0.5 * hk;
            for (double lzeta : {-1.0, 1.0}) {
                const ChMatrix33<> S_loc = R.transpose() * sh->GetPK2Stress((double)kl, 0.0, 0.0, lzeta) * R;
                acc.Push(Mat33ToVoigt(S_loc));
            }
            if (need_shell_res && hk > 0.0) {
                const double w_dz = 0.5 * hk;
                for (double zg : {-g, g}) {
                    const double z_phys = z_phys_mid + 0.5 * hk * zg;
                    const ChMatrix33<> S_loc = R.transpose() * sh->GetPK2Stress((double)kl, 0.0, 0.0, zg) * R;
                    acc.shell_res[0] += w_dz * S_loc(0, 0);
                    acc.shell_res[1] += w_dz * S_loc(1, 1);
                    acc.shell_res[2] += w_dz * 0.5 * (S_loc(0, 1) + S_loc(1, 0));
                    acc.shell_res[3] += w_dz * z_phys * S_loc(0, 0);
                    acc.shell_res[4] += w_dz * z_phys * S_loc(1, 1);
                    acc.shell_res[5] += w_dz * z_phys * 0.5 * (S_loc(0, 1) + S_loc(1, 0));
                    acc.shell_res[6] += w_dz * 0.5 * (S_loc(0, 2) + S_loc(2, 0));
                    acc.shell_res[7] += w_dz * 0.5 * (S_loc(1, 2) + S_loc(2, 1));
                }
            }
            z_acc += hk;
        }
    };
    if (auto s3443 = std::dynamic_pointer_cast<ChElementShellANCF_3443>(e)) {
        eval_ancf_layered_shell(s3443);
        return;
    }
    if (auto s3833 = std::dynamic_pointer_cast<ChElementShellANCF_3833>(e)) {
        eval_ancf_layered_shell(s3833);
        return;
    }

    // 4. ANCF continuum beams (3243, 3333)
    auto eval_ancf_beam = [&](auto& bm) {
        if (!sys_initialized)
            return;
        static const double pts[6][2] = {{1.0, 1.0}, {1.0, -1.0}, {-1.0, 1.0}, {-1.0, -1.0}, {1.0, 0.0}, {0.0, 1.0}};
        for (double xi : {-1.0, 0.0, 1.0}) {
            ChVector3d pos(0, 0, 0);
            bm->EvaluateSectionPoint(xi, pos);
            for (int j = 0; j < 6; ++j) {
                const ChMatrix33<> S = bm->GetPK2Stress(xi, pts[j][0], pts[j][1]);
                acc.Push(Mat33ToVoigt(S), &pos);
            }
        }
    };
    if (auto b3243 = std::dynamic_pointer_cast<ChElementBeamANCF_3243>(e)) {
        eval_ancf_beam(b3243);
        return;
    }
    if (auto b3333 = std::dynamic_pointer_cast<ChElementBeamANCF_3333>(e)) {
        eval_ancf_beam(b3333);
        return;
    }

    // 5. Bars
    if (auto bar = std::dynamic_pointer_cast<ChElementBar>(e)) {
        const double sg = bar->GetStress();
        acc.Push({sg, 0.0, 0.0, 0.0, 0.0, 0.0});
        return;
    }

    // 6. Euler / Timoshenko / Timoshenko FPM / ANCF cable beams (non-IGA)
    if (auto bm = std::dynamic_pointer_cast<ChElementBeam>(e)) {
        if (std::dynamic_pointer_cast<ChElementBeamIGA>(e))
            return;  // handled at part level via nodal equilibrium cuts
        const BeamSectionStressProps props = BeamPropsFromElement(e);
        if (props.area <= 0.0 && props.iy <= 0.0 && props.iz <= 0.0)
            return;
        for (double eta : {-1.0, 0.0, 1.0}) {
            ChVector3d fl(0), ml(0), pos(0);
            ChQuaternion<> rot;
            bm->EvaluateSectionForceTorque(eta, fl, ml);
            bm->EvaluateSectionFrame(eta, pos, rot);
            double sx_pos = 0.0, sx_neg = 0.0, tau = 0.0;
            BeamCutFiberStresses(fl, ml, props, sx_pos, sx_neg, tau);
            acc.Push({sx_pos, 0.0, 0.0, tau, 0.0, 0.0}, &pos);
            acc.Push({sx_neg, 0.0, 0.0, tau, 0.0, 0.0}, &pos);
        }
        return;
    }
}

}  // namespace

extern "C" {

// Peak combined von Mises stress [Pa] of a beam part (IGA, Euler, Timoshenko, Timoshenko FPM, ANCF 3243/3333)
// combining axial force N, biaxial bending moments My & Mz, and torsional torque T.
// Writes peak station global coordinates [x, y, z] [m] into loc_out when non-null.
double omp_beam_stress_loc(OmpSys* s, int part, double c, double area, double inertia, double* loc_out) {
    if (loc_out) {
        loc_out[0] = loc_out[1] = loc_out[2] = 0.0;
    }
    if (!s || part < 0 || part >= (int)s->parts.size())
        return std::nan("");
    std::vector<std::shared_ptr<ChElementBeamIGA>> igas;
    std::vector<std::shared_ptr<ChElementBase>> ancfs;
    std::vector<std::shared_ptr<ChElementBeam>> beams;
    std::shared_ptr<ChElementBase> first_el;
    for (auto& e : s->parts[part].elems) {
        if (auto b = std::dynamic_pointer_cast<ChElementBeamIGA>(e)) {
            if (!first_el)
                first_el = b;
            igas.push_back(b);
        } else if (std::dynamic_pointer_cast<ChElementBeamANCF_3243>(e) ||
                   std::dynamic_pointer_cast<ChElementBeamANCF_3333>(e)) {
            if (!first_el)
                first_el = e;
            ancfs.push_back(e);
        } else if (auto bm = std::dynamic_pointer_cast<ChElementBeam>(e)) {
            if (std::dynamic_pointer_cast<ChElementBeamEuler>(e) ||
                std::dynamic_pointer_cast<ChElementBeamTaperedTimoshenko>(e) ||
                std::dynamic_pointer_cast<ChElementBeamTaperedTimoshenkoFPM>(e) ||
                std::dynamic_pointer_cast<ChElementCableANCF>(e)) {
                if (!first_el)
                    first_el = bm;
                beams.push_back(bm);
            }
        }
    }
    if (!first_el)
        return std::nan("");
    const BeamSectionStressProps props = BeamPropsFromElement(first_el, c, area, inertia);
    double mx = 0.0;
    ChVector3d best_pos(0, 0, 0);
    bool have_pos = false;
    auto take = [&](double vm, const ChVector3d& pos) {
        if (!have_pos || vm > mx) {
            mx = vm;
            best_pos = pos;
            have_pos = true;
        }
    };
    try {
        if (!igas.empty()) {
            IgaSectionCutsPos(s, igas, [&](int, const ChVector3d& pos, const ChVector3d& fl, const ChVector3d& ml) {
                take(BeamCutVonMises(fl, ml, props), pos);
            });
        } else if (!ancfs.empty()) {
            AncfBeamSectionCutsPos(s, ancfs, [&](const ChVector3d& pos, const ChVector3d& fl, const ChVector3d& ml) {
                take(BeamCutVonMises(fl, ml, props), pos);
            });
        } else if (!beams.empty()) {
            std::vector<double> buf(18 * beams.size(), 0.0);
            std::vector<ChVector3d> pos_buf(3 * beams.size(), VNULL);
            bool have_frame = false;
            LinearEval(s, (int)buf.size(), buf.data(), [&](double* res) {
                const double etas[3] = {-1.0, 0.0, 1.0};
                for (size_t i = 0; i < beams.size(); i++) {
                    for (int j = 0; j < 3; j++) {
                        ChVector3d F(0), M(0);
                        beams[i]->EvaluateSectionForceTorque(etas[j], F, M);
                        if (!have_frame) {
                            ChQuaternion<> q;
                            beams[i]->EvaluateSectionFrame(etas[j], pos_buf[3 * i + j], q);
                        }
                        size_t o = 18 * i + 6 * j;
                        res[o + 0] = F.x();
                        res[o + 1] = F.y();
                        res[o + 2] = F.z();
                        res[o + 3] = M.x();
                        res[o + 4] = M.y();
                        res[o + 5] = M.z();
                    }
                }
                have_frame = true;
            });
            for (size_t i = 0; i < 3 * beams.size(); i++) {
                ChVector3d fl(buf[6 * i + 0], buf[6 * i + 1], buf[6 * i + 2]);
                ChVector3d ml(buf[6 * i + 3], buf[6 * i + 4], buf[6 * i + 5]);
                take(BeamCutVonMises(fl, ml, props), pos_buf[i]);
            }
        }
    } catch (...) {
        return std::nan("");
    }
    if (loc_out && have_pos) {
        loc_out[0] = best_pos.x();
        loc_out[1] = best_pos.y();
        loc_out[2] = best_pos.z();
    }
    return mx;
}

double omp_beam_stress(OmpSys* s, int part, double c, double area, double inertia) {
    return omp_beam_stress_loc(s, part, c, area, inertia, nullptr);
}

// Single-pass elemental stress tensor, invariants, shell section resultants, and peak von Mises
// location for an FE part (part_id >= 0) or deforming multiphysics solid (part_id < 0, solid = -part_id - 1).
int omp_fe_part_stress_all(OmpSys* s,
                           int part_id,
                           int max_elems,
                           double* tensor_out,
                           double* vm_out,
                           double* s1_out,
                           double* s3_out,
                           double* tresca_out,
                           double* hydro_out,
                           double* shell_res_out,
                           double* max_info_out,
                           int* max_elem_out) {
    if (max_info_out) {
        max_info_out[0] = max_info_out[1] = max_info_out[2] = max_info_out[3] = 0.0;
    }
    if (max_elem_out) {
        *max_elem_out = -1;
    }
    if (!s)
        return 0;

    double best_vm = -1.0;
    ChVector3d best_pos(0, 0, 0);
    int best_elem = -1;
    const bool ready = s->sys.IsInitialized();

    auto write_elem = [&](int i, int n_write, const ElemStressAccum& acc, const ChVector3d& elem_pos) {
        if (i < n_write) {
            if (tensor_out) {
                for (int k = 0; k < 6; ++k)
                    tensor_out[6 * i + k] = acc.crit_tensor[k];
            }
            if (vm_out)
                vm_out[i] = acc.vm;
            if (s1_out)
                s1_out[i] = acc.s1;
            if (s3_out)
                s3_out[i] = acc.s3;
            if (tresca_out)
                tresca_out[i] = acc.tresca;
            if (hydro_out)
                hydro_out[i] = acc.hydro;
            if (shell_res_out) {
                for (int k = 0; k < 8; ++k)
                    shell_res_out[8 * i + k] = acc.shell_res[k];
            }
        }
        if (acc.vm > best_vm || best_elem < 0) {
            best_vm = acc.vm;
            best_elem = i;
            best_pos = acc.has_crit_pos ? acc.crit_pos : elem_pos;
        }
    };

    auto finish_max = [&]() {
        if (max_info_out && best_elem >= 0) {
            max_info_out[0] = std::max(0.0, best_vm);
            max_info_out[1] = best_pos.x();
            max_info_out[2] = best_pos.y();
            max_info_out[3] = best_pos.z();
        }
        if (max_elem_out) {
            *max_elem_out = best_elem;
        }
    };

    // Multiphysics deforming solid (part_id < 0 => solid = -part_id - 1)
    if (part_id < 0) {
        try {
            auto& ms = GetMp(s, -part_id - 1);
            const int ne = (int)ms.elems.size();
            const int n_write = max_elems > 0 ? std::min(ne, max_elems) : 0;
            auto m_td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
            auto m_d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
            for (int i = 0; i < ne; ++i) {
                ElemStressAccum acc;
                ChVector3d cpos(0, 0, 0);
                try {
                    auto& el = ms.elems[i];
                    if (ms.df) {
                        const unsigned int nn = el->GetNumNodes();
                        for (unsigned int k = 0; k < nn; ++k) {
                            if (auto fn = std::dynamic_pointer_cast<ChNodeFEAfieldXYZ>(el->GetNode(k)))
                                cpos += ms.df->NodeData(fn).GetPos();
                        }
                        if (nn > 0)
                            cpos /= (double)nn;
                    }
                    if (ready && (m_td || m_d)) {
                        ChVectorDynamic<> Fi;
                        if (MpElementLoads(ms, el, Fi)) {
                            auto take_mp = [&](const ChMatrix33d& F, const ChStressTensor<>& S_pk2) {
                                ChMatrix33d S;
                                S_pk2.ConvertToMatrix(S);
                                const double J = F.determinant();
                                if (std::abs(J) < 1e-12)
                                    return;
                                const ChMatrix33d sig = (1.0 / J) * F * S * F.transpose();
                                acc.Push(Mat33ToVoigt(sig));
                            };
                            if (m_td) {
                                for (auto& a : m_td->ElementData(el).matpoints_data_aux)
                                    take_mp(a.F, a.S_pk2);
                            } else if (m_d) {
                                for (auto& a : m_d->ElementData(el).matpoints_data_aux)
                                    take_mp(a.F, a.S_pk2);
                            }
                        }
                    }
                } catch (...) {
                }
                acc.Finalize();
                write_elem(i, n_write, acc, cpos);
            }
            finish_max();
            return ne;
        } catch (...) {
            return 0;
        }
    }

    if (part_id >= (int)s->parts.size())
        return 0;
    auto& p = s->parts[part_id];
    const int ne = (int)p.elems.size();
    const int n_write = max_elems > 0 ? std::min(ne, max_elems) : 0;
    if (ne == 0)
        return 0;

    // Special part-level path for IGA beams (nodal equilibrium cuts across spans)
    if (p.code == OMP_ELEM_BEAM_IGA) {
        try {
            std::vector<std::shared_ptr<ChElementBeamIGA>> igas;
            igas.reserve(p.elems.size());
            for (auto& el : p.elems)
                if (auto b = std::dynamic_pointer_cast<ChElementBeamIGA>(el))
                    igas.push_back(b);
            if (!igas.empty()) {
                const BeamSectionStressProps props = BeamPropsFromElement(igas[0]);
                // Map each IGA control point to the element(s) referencing it
                std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes;
                std::unordered_map<ChNodeFEAbase*, int> nidx;
                std::vector<std::vector<int>> node_to_elems;
                for (int ei = 0; ei < (int)igas.size(); ++ei) {
                    for (unsigned int k = 0; k < igas[ei]->GetNumNodes(); ++k) {
                        auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(igas[ei]->GetNode(k));
                        if (!nd)
                            continue;
                        auto it = nidx.find(nd.get());
                        int id = 0;
                        if (it == nidx.end()) {
                            id = (int)nodes.size();
                            nidx[nd.get()] = id;
                            nodes.push_back(nd);
                            node_to_elems.emplace_back();
                        } else {
                            id = it->second;
                        }
                        node_to_elems[id].push_back(ei);
                    }
                }
                std::vector<ElemStressAccum> accs(igas.size());
                IgaSectionCutsPos(s, igas, [&](int k, const ChVector3d& pos, const ChVector3d& fl, const ChVector3d& ml) {
                    double sx_pos = 0.0, sx_neg = 0.0, tau = 0.0;
                    BeamCutFiberStresses(fl, ml, props, sx_pos, sx_neg, tau);
                    if (k >= 0 && k < (int)node_to_elems.size()) {
                        for (int ei : node_to_elems[k]) {
                            accs[ei].Push({sx_pos, 0.0, 0.0, tau, 0.0, 0.0}, &pos);
                            accs[ei].Push({sx_neg, 0.0, 0.0, tau, 0.0, 0.0}, &pos);
                        }
                    }
                });
                for (int i = 0; i < (int)igas.size(); ++i) {
                    accs[i].Finalize();
                    write_elem(i, n_write, accs[i], ElementCentroid(igas[i]));
                }
                finish_max();
                return (int)igas.size();
            }
        } catch (...) {
        }
    }

    // Special part-level path for linearized static Euler/Timoshenko/Cable beams
    if (s->lin.on && (p.code == OMP_ELEM_BEAM_EULER || p.code == OMP_ELEM_BEAM_TIMOSHENKO ||
                      p.code == OMP_ELEM_BEAM_TIMOSHENKO_FPM || p.code == OMP_ELEM_CABLE_ANCF)) {
        try {
            std::vector<std::shared_ptr<ChElementBeam>> beams;
            beams.reserve(p.elems.size());
            for (auto& el : p.elems)
                if (auto bm = std::dynamic_pointer_cast<ChElementBeam>(el))
                    beams.push_back(bm);
            if ((int)beams.size() == ne) {
                std::vector<double> buf(18 * beams.size(), 0.0);
                std::vector<ChVector3d> pos_buf(3 * beams.size(), VNULL);
                bool have_frame = false;
                LinearEval(s, (int)buf.size(), buf.data(), [&](double* res) {
                    const double etas[3] = {-1.0, 0.0, 1.0};
                    for (size_t i = 0; i < beams.size(); ++i) {
                        for (int j = 0; j < 3; ++j) {
                            ChVector3d F(0), M(0);
                            beams[i]->EvaluateSectionForceTorque(etas[j], F, M);
                            if (!have_frame) {
                                ChQuaternion<> q;
                                beams[i]->EvaluateSectionFrame(etas[j], pos_buf[3 * i + j], q);
                            }
                            size_t o = 18 * i + 6 * j;
                            res[o + 0] = F.x();
                            res[o + 1] = F.y();
                            res[o + 2] = F.z();
                            res[o + 3] = M.x();
                            res[o + 4] = M.y();
                            res[o + 5] = M.z();
                        }
                    }
                    have_frame = true;
                });
                const BeamSectionStressProps props = BeamPropsFromElement(beams[0]);
                for (int i = 0; i < ne; ++i) {
                    ElemStressAccum acc;
                    for (int j = 0; j < 3; ++j) {
                        size_t o = 18 * (size_t)i + 6 * (size_t)j;
                        ChVector3d fl(buf[o + 0], buf[o + 1], buf[o + 2]);
                        ChVector3d ml(buf[o + 3], buf[o + 4], buf[o + 5]);
                        double sx_pos = 0.0, sx_neg = 0.0, tau = 0.0;
                        BeamCutFiberStresses(fl, ml, props, sx_pos, sx_neg, tau);
                        acc.Push({sx_pos, 0.0, 0.0, tau, 0.0, 0.0}, &pos_buf[3 * (size_t)i + (size_t)j]);
                        acc.Push({sx_neg, 0.0, 0.0, tau, 0.0, 0.0}, &pos_buf[3 * (size_t)i + (size_t)j]);
                    }
                    acc.Finalize();
                    write_elem(i, n_write, acc, ElementCentroid(beams[i]));
                }
                finish_max();
                return ne;
            }
        } catch (...) {
        }
    }

    const bool need_shell_res = (shell_res_out != nullptr);
    for (int i = 0; i < ne; ++i) {
        ElemStressAccum acc;
        ChVector3d cpos(0, 0, 0);
        try {
            cpos = ElementCentroid(p.elems[i]);
            EvaluateSingleElementAll(p.elems[i], ready, need_shell_res, acc);
        } catch (...) {
        }
        acc.Finalize();
        write_elem(i, n_write, acc, cpos);
    }
    finish_max();
    return ne;
}

}  // extern "C"

namespace {
// Computes contact normal force sum, tangential force sum, and peak contact pressure [Pa]
// over all contacts involving an FE contact mesh `target_mesh`.
struct OmpFeContactStatsCallback : public ChContactContainer::ReportContactCallback {
    const ChPhysicsItem* target_mesh = nullptr;
    int count = 0;
    double normal_sum = 0.0;
    double tang_sum = 0.0;
    double max_pressure = 0.0;

    static double ContactableArea(ChContactable* obj, double eff_radius) {
        if (!obj)
            return 0.0;
        if (auto* t = dynamic_cast<ChContactTriangleXYZ*>(obj))
            return 0.5 * Vcross(t->GetPos2() - t->GetPos1(), t->GetPos3() - t->GetPos1()).Length();
        if (auto* t = dynamic_cast<ChContactTriangleXYZRot*>(obj))
            return 0.5 * Vcross(t->GetPos2() - t->GetPos1(), t->GetPos3() - t->GetPos1()).Length();
        if (auto* t = dynamic_cast<ChContactTriangleFieldXYZ*>(obj))
            return 0.5 * Vcross(t->GetPos2() - t->GetPos1(), t->GetPos3() - t->GetPos1()).Length();
        const double r = std::max(eff_radius, 1e-6);
        if (auto* sg = dynamic_cast<ChContactSegmentXYZ*>(obj)) {
            const double len = (sg->GetPos2() - sg->GetPos1()).Length();
            return std::max(2.0 * r * len, CH_PI * r * r);
        }
        if (auto* sg = dynamic_cast<ChContactSegmentXYZRot*>(obj)) {
            const double len = (sg->GetPos2() - sg->GetPos1()).Length();
            return std::max(2.0 * r * len, CH_PI * r * r);
        }
        return CH_PI * r * r;
    }

    bool OnReportContact(const ChVector3d&,
                         const ChVector3d&,
                         const ChMatrix33<>&,
                         double,
                         double eff_radius,
                         const ChVector3d& react_forces,
                         const ChVector3d&,
                         ChContactable* objA,
                         ChContactable* objB,
                         int) override {
        const bool hitA = (objA && objA->GetPhysicsItem() == target_mesh);
        const bool hitB = (objB && objB->GetPhysicsItem() == target_mesh);
        if (!hitA && !hitB)
            return true;
        const double fn = std::abs(react_forces.x());
        const double ft = std::hypot(react_forces.y(), react_forces.z());
        normal_sum += fn;
        tang_sum += ft;
        const double area = ContactableArea(hitA ? objA : objB, eff_radius);
        if (area > 1e-18)
            max_pressure = std::max(max_pressure, fn / area);
        ++count;
        return true;
    }
};
}  // namespace

extern "C" {

int omp_fe_contact_stats(OmpSys* s, int part_id, double* normal_sum, double* tang_sum, double* max_pressure) {
    if (normal_sum)
        *normal_sum = 0.0;
    if (tang_sum)
        *tang_sum = 0.0;
    if (max_pressure)
        *max_pressure = 0.0;
    if (!s)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        auto cc = s->sys.GetContactContainer();
        if (!cc)
            return 0;
        const ChPhysicsItem* target = nullptr;
        if (part_id >= 0) {
            if (part_id >= (int)s->parts.size())
                return 0;
            target = s->parts[part_id].mesh.get();
        } else {
            const int solid = -part_id - 1;
            if (solid < 0 || solid >= (int)s->mp.size())
                return 0;
            const std::string want = "omp_mp_contact_" + std::to_string(solid);
            for (const auto& m : s->sys.GetMeshes()) {
                if (m && m->GetName() == want) {
                    target = m.get();
                    break;
                }
            }
        }
        if (!target)
            return 0;
        auto cb = chrono_types::make_shared<OmpFeContactStatsCallback>();
        cb->target_mesh = target;
        cc->ReportAllContacts(cb);
        if (normal_sum)
            *normal_sum = cb->normal_sum;
        if (tang_sum)
            *tang_sum = cb->tang_sum;
        if (max_pressure)
            *max_pressure = cb->max_pressure;
        return cb->count;
    });
}

int omp_node_count(OmpSys* s) {
    return s ? (int)s->nodes.size() : 0;
}

void omp_node_get(OmpSys* s, int node, double out[7]) {
    if (!s || !out)
        return;
    omp_guarded(s, [&]() {
        if (node < 0 || node >= (int)s->nodes.size())
            return;
        auto& nb = s->nodes[node];
        switch (s->NodeKindOf(node)) {
            case omp::NodeKind::XyzRot: {
                auto* nr = static_cast<ChNodeFEAxyzrot*>(nb.get());
                auto p = nr->GetPos();
                auto q = nr->GetRot();
                double v[7] = {p.x(), p.y(), p.z(), q.e0(), q.e1(), q.e2(), q.e3()};
                std::memcpy(out, v, sizeof(v));
                break;
            }
            case omp::NodeKind::Xyz: {
                auto p = static_cast<ChNodeFEAxyz*>(nb.get())->GetPos();
                double v[7] = {p.x(), p.y(), p.z(), 1, 0, 0, 0};
                std::memcpy(out, v, sizeof(v));
                break;
            }
            case omp::NodeKind::XyzP: {
                auto p = static_cast<ChNodeFEAxyzP*>(nb.get())->GetPos();
                double v[7] = {p.x(), p.y(), p.z(), 1, 0, 0, 0};
                std::memcpy(out, v, sizeof(v));
                break;
            }
            case omp::NodeKind::Other:
                break;
        }
    });
}

void omp_nodes_pos(OmpSys* s, int first, int count, double* out) {
    if (!out || count <= 0)
        return;
    std::fill(out, out + static_cast<size_t>(count) * 3, 0.0);
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (s->node_kinds.size() < s->nodes.size())
            s->SyncNodeKinds();
        const int total = (int)s->nodes.size();
        for (int i = 0; i < count; i++) {
            const int id = first + i;
            if (id < 0 || id >= total)
                continue;
            ChVector3d p(0, 0, 0);
            switch (s->node_kinds[(size_t)id]) {
                case omp::NodeKind::XyzRot:
                    p = static_cast<ChNodeFEAxyzrot*>(s->nodes[id].get())->GetPos();
                    break;
                case omp::NodeKind::Xyz:
                    p = static_cast<ChNodeFEAxyz*>(s->nodes[id].get())->GetPos();
                    break;
                case omp::NodeKind::XyzP:
                    p = static_cast<ChNodeFEAxyzP*>(s->nodes[id].get())->GetPos();
                    break;
                case omp::NodeKind::Other:
                    break;
            }
            out[3 * i] = p.x();
            out[3 * i + 1] = p.y();
            out[3 * i + 2] = p.z();
        }
    });
}

void omp_nodes_field(OmpSys* s, int first, int count, double* out) {
    if (!out || count <= 0)
        return;
    std::fill(out, out + static_cast<size_t>(count), 0.0);
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (s->node_kinds.size() < s->nodes.size())
            s->SyncNodeKinds();
        const int total = (int)s->nodes.size();
        for (int i = 0; i < count; i++) {
            const int n = first + i;
            if (n >= 0 && n < total && s->node_kinds[(size_t)n] == omp::NodeKind::XyzP)
                out[i] = static_cast<ChNodeFEAxyzP*>(s->nodes[n].get())->GetFieldVal();
        }
    });
}

void omp_node_fix(OmpSys* s, int node, int fixed) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (node >= 0 && node < (int)s->nodes.size())
            s->nodes[node]->SetFixed(fixed != 0);
    });
}

int omp_node_fix_pos(OmpSys* s, int node) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto& n = s->nodes[node];
    // ANCF slope nodes (ChNodeFEAxyzD / DD / DDD): disabling position while leaving slopes
    // free creates a partially-fixed node where GetNumCoordsVelLevel() > CountActiveVariables(),
    // shifting descriptor variable offsets relative to state-vector offsets in LoadResidual_CqL.
    // Pinning via a 3-DOF ChLinkNodeFrameGeneric constraint keeps state and descriptor offsets
    // aligned while leaving all slope coordinates unconstrained.
    if (std::dynamic_pointer_cast<ChNodeFEAxyzD>(n)) {
        const double mask[3] = {1.0, 1.0, 1.0};
        const int id = omp_node_support_add(s, node, mask);
        if (id < 0)
            return -2;
        return id;
    }
    n->SetFixed(true);
    return -1;
    OMP_CATCH(-2)
}

int omp_node_slope_support_add(OmpSys* s, int node, const double rot_mask[3]) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzD>(s->nodes[node]);
    if (!nd || nd->IsFixed())
        return 0;
    const bool lock[3] = {rot_mask[0] > 0.5, rot_mask[1] > 0.5, rot_mask[2] > 0.5};
    if (!lock[0] && !lock[1] && !lock[2])
        return 0;
    const ChVector3d axes[3] = {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1)};
    const int n_slopes = AncfSlopeCount(nd);
    int added = 0;
    for (int k = 1; k <= n_slopes; ++k) {
        ChVector3d d0 = AncfSlopeVec(nd, k);
        const double dlen = d0.Length();
        if (dlen < 1e-6)
            continue;
        ChVector3d dhat = d0 / dlen;
        // Orthonormalize {e_j x dhat : lock[j]} inside the 2D plane orthogonal to dhat so that
        // no redundant constraints are ever emitted even on inclined beams or full masks.
        std::vector<ChVector3d> basis;
        for (int j = 0; j < 3; ++j) {
            if (!lock[j])
                continue;
            ChVector3d u = Vcross(axes[j], dhat);
            for (const auto& b : basis)
                u -= b * u.Dot(b);
            const double un = u.Length();
            if (un > 1e-6) {
                basis.push_back(u / un);
                if (basis.size() == 2)
                    break;
            }
        }
        if (!basis.empty()) {
            auto ls = chrono_types::make_shared<OmpLinkAncfSlopeFrame>();
            ls->Initialize(nd, s->Ground(), k, basis);
            s->sys.Add(ls);
            added += (int)basis.size();
        }
    }
    return added;
    OMP_CATCH(-1)
}

int omp_bst_clamp_edges(OmpSys* s, const int* nodes, int n) {
    OMP_TRY
    std::set<ChNodeFEAbase*> want;
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id");
        want.insert(s->nodes[nodes[i]].get());
    }
    int count = 0;
    for (auto& part : s->parts) {
        if (part.code != 24)
            continue;
        for (auto& el : part.elems) {
            auto b = std::dynamic_pointer_cast<ChElementShellBST>(el);
            if (!b)
                continue;
            // edge k is opposite to node k; boundary edges have no neighbour node
            for (unsigned int k = 0; k < 3; k++)
                if (!b->GetNodeNeighbour(k) && want.count(b->GetNodeMainTriangle((k + 1) % 3).get()) &&
                    want.count(b->GetNodeMainTriangle((k + 2) % 3).get())) {
                    b->SetEdgeClamped(k, true);
                    count++;
                }
        }
    }
    return count;
    OMP_CATCH(-1)
}

int omp_node_attach(OmpSys* s, int node, int body) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto b = s->Body(body);
    auto& nb = s->nodes[node];
    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        auto l = chrono_types::make_shared<ChLinkMateFix>();
        // a connector body at rest takes the velocity of the node it is attached to (else the first steps jump)
        if (!b->IsFixed() && b->GetPosDt().Length2() == 0) {
            b->SetPosDt(nr->GetPosDt());
            b->SetAngVelParent(nr->GetAngVelParent());
        }
        l->Initialize(nr, b, ChFrame<>(nr->GetPos(), QUNIT));
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 0, l);
    }
    if (auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzD>(nb)) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        if (!b->IsFixed() && b->GetPosDt().Length2() == 0)
            b->SetPosDt(nd->GetPosDt());
        l->Initialize(nd, b);
        s->sys.Add(l);
        // ANCF beams/shells/solids (xyzDD / xyzDDD / 3423 shell) and fixed-anchor cables clamp
        // director slopes to the body; a cable attached to a moving/auxiliary body (e.g. moving pin
        // via prescribed_motion, fairlead shackle) stays pinned (position-only) unless an explicit
        // slope_clamp component is wired.
        if (AncfSlopeCount(nd) >= 2 || b->IsFixed() || !IsCableAncfNode(s, nd.get()))
            AddAncfFrameSlopeLinks(s, nd, b);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        if (!b->IsFixed() && b->GetPosDt().Length2() == 0)
            b->SetPosDt(nx->GetPosDt());
        l->Initialize(nx, b);
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    throw std::runtime_error("this node type (scalar field / curvature) cannot be attached to a body");
    OMP_CATCH(-1)
}

int omp_nodes_set_vel(OmpSys* s, int first, int count, const double vel[3]) {
    OMP_TRY
    for (int i = first; i < first + count && i < (int)s->nodes.size(); i++) {
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[i]))
            nr->SetPosDt(V(vel));
        else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[i]))
            nx->SetPosDt(V(vel));
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_node_weld(OmpSys* s, int a, int b) {
    OMP_TRY
    if (a < 0 || b < 0 || a >= (int)s->nodes.size() || b >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto ra = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[a]);
    auto rb = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[b]);
    if (ra && rb) {
        auto l = chrono_types::make_shared<ChLinkMateFix>();
        l->Initialize(ra, rb, ChFrame<>(rb->GetPos(), QUNIT));
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 0, l);
    }
    auto da = std::dynamic_pointer_cast<ChNodeFEAxyzD>(s->nodes[a]);
    auto db = std::dynamic_pointer_cast<ChNodeFEAxyzD>(s->nodes[b]);
    if (da && db) {
        auto l = chrono_types::make_shared<ChLinkNodeNode>();
        l->Initialize(da, db);
        s->sys.Add(l);
        const int n_slopes = std::min(AncfSlopeCount(da), AncfSlopeCount(db));
        for (int k = 1; k <= n_slopes; ++k) {
            ChVector3d sa = AncfSlopeVec(da, k), sb = AncfSlopeVec(db, k);
            const double la = sa.Length(), lb = sb.Length();
            if (la < 1e-6 || lb < 1e-6)
                continue;
            const double tol = 1e-3 * std::max(la, lb);
            double sign = 0.0;
            if ((sa - sb).Length() <= tol)
                sign = 1.0;
            else if ((sa + sb).Length() <= tol)
                sign = -1.0;
            if (sign != 0.0) {
                auto ls = chrono_types::make_shared<OmpLinkAncfSlopeNode>();
                ls->Initialize(da, db, k, sign);
                s->sys.Add(ls);
            }
        }
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    if (ra && db) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        l->Initialize(db, ra);
        s->sys.Add(l);
        AddAncfFrameSlopeLinks(s, db, ra);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    if (rb && da) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        l->Initialize(da, rb);
        s->sys.Add(l);
        AddAncfFrameSlopeLinks(s, da, rb);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    auto xa = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[a]);
    auto xb = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[b]);
    if (xa && xb) {
        auto l = chrono_types::make_shared<ChLinkNodeNode>();
        l->Initialize(xa, xb);
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    if (ra && xb) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        l->Initialize(xb, ra);
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    if (rb && xa) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
        l->Initialize(xa, rb);
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 1, l);
    }
    throw std::runtime_error("these node types cannot be welded");
    OMP_CATCH(-1)
}

int omp_node_load(OmpSys* s, int node, const double f[3], int fn) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto nb = s->nodes[node];
    auto fun = s->Fn(fn);
    ChVector3d F = V(f);
    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        s->loads_fn.push_back([s, nr, fun, F](double t) { nr->SetForce(nr->GetForce() + F * (s->load_scale * fun->GetVal(t))); });
    } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        s->loads_fn.push_back([s, nx, fun, F](double t) { nx->SetForce(nx->GetForce() + F * (s->load_scale * fun->GetVal(t))); });
    } else {
        throw std::runtime_error("forces need nodes with a position degree of freedom");
    }
    s->loaded_nodes.insert(node);
    return (int)s->loads_fn.size() - 1;
    OMP_CATCH(-1)
}

}  // extern "C"

// Follower pressure over a single deformed FE surface triangle (n0, n1, n2):
//   f_a = (1/6) * p_eff(t) * (x1 - x0) x (x2 - x0),   a = 0, 1, 2
// with p_eff(t) = p_scale * load_scale * fn(t).
// Analytical load-stiffness Jacobian K_{a,b} = -df_a / dx_b (R = 0, M = 0):
//   K_{a,0} = c * S(x1 - x2),  K_{a,1} = c * S(x2 - x0),  K_{a,2} = c * S(x0 - x1),
// where c = p_eff / 6 and S(v) u = v x u.
class OmpLoadFollowerPressure : public ChLoadCustomMultiple {
  public:
    OmpLoadFollowerPressure(const OmpSys* sys_ptr,
                            std::shared_ptr<ChNodeFEAxyz> n0,
                            std::shared_ptr<ChNodeFEAxyz> n1,
                            std::shared_ptr<ChNodeFEAxyz> n2,
                            double p_scale,
                            std::shared_ptr<ChFunction> fn)
        : ChLoadCustomMultiple(n0, n1, n2), m_sys(sys_ptr), m_p_scale(p_scale), m_fn(std::move(fn)) {
        int po = 0;
        int vo = 0;
        for (int a = 0; a < 3; ++a) {
            m_pos_off[a] = po;
            m_vel_off[a] = vo;
            po += (int)loadables[a]->GetLoadableNumCoordsPosLevel();
            vo += (int)loadables[a]->GetLoadableNumCoordsVelLevel();
        }
        m_n_vel = vo;
    }

    virtual OmpLoadFollowerPressure* Clone() const override { return new OmpLoadFollowerPressure(*this); }

    virtual bool IsStiff() override { return true; }

    static inline Eigen::Matrix3d Skew(const ChVector3d& v) {
        Eigen::Matrix3d S;
        S << 0.0, -v.z(), v.y(),
             v.z(), 0.0, -v.x(),
            -v.y(), v.x(), 0.0;
        return S;
    }

    void ReadPositions(ChState* state_x, ChVector3d x[3]) const {
        for (int a = 0; a < 3; ++a) {
            if (state_x) {
                const int o = m_pos_off[a];
                x[a] = ChVector3d((*state_x)(o), (*state_x)(o + 1), (*state_x)(o + 2));
            } else {
                x[a] = std::dynamic_pointer_cast<ChNodeFEAxyz>(loadables[a])->GetPos();
            }
        }
    }

    double EffectiveC() const {
        const double t = m_sys ? m_sys->sys.GetChTime() : 0.0;
        const double ls = m_sys ? m_sys->load_scale : 1.0;
        const double fv = m_fn ? m_fn->GetVal(t) : 1.0;
        return (m_p_scale * ls * fv) / 6.0;
    }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* /*state_w*/) override {
        ChVector3d x[3];
        ReadPositions(state_x, x);
        const double c = EffectiveC();
        const ChVector3d e1 = x[1] - x[0];
        const ChVector3d e2 = x[2] - x[0];
        const ChVector3d fa = (e1 % e2) * c;
        load_Q.setZero();
        for (int a = 0; a < 3; ++a) {
            load_Q.segment(m_vel_off[a], 3) = fa.eigen();
        }
    }

    virtual void ComputeJacobian(ChState* state_x, ChStateDelta* /*state_w*/) override {
        if (!m_jacobians)
            return;
        ChVector3d x[3];
        ReadPositions(state_x, x);
        const double c = EffectiveC();
        const ChVector3d e1 = x[1] - x[0];
        const ChVector3d e2 = x[2] - x[0];
        const ChVector3d fa = (e1 % e2) * c;
        load_Q.setZero();
        for (int a = 0; a < 3; ++a) {
            load_Q.segment(m_vel_off[a], 3) = fa.eigen();
        }
        const Eigen::Matrix3d K0 = c * Skew(x[1] - x[2]);
        const Eigen::Matrix3d K1 = c * Skew(e2);
        const Eigen::Matrix3d K2 = -c * Skew(e1);
        m_jacobians->K.setZero(m_n_vel, m_n_vel);
        m_jacobians->R.setZero(m_n_vel, m_n_vel);
        m_jacobians->M.setZero(m_n_vel, m_n_vel);
        for (int a = 0; a < 3; ++a) {
            const int ro = m_vel_off[a];
            m_jacobians->K.block<3, 3>(ro, m_vel_off[0]) = K0;
            m_jacobians->K.block<3, 3>(ro, m_vel_off[1]) = K1;
            m_jacobians->K.block<3, 3>(ro, m_vel_off[2]) = K2;
        }
    }

  private:
    const OmpSys* m_sys;
    double m_p_scale;
    std::shared_ptr<ChFunction> m_fn;
    int m_pos_off[3] = {0, 3, 6};
    int m_vel_off[3] = {0, 3, 6};
    int m_n_vel = 9;
};

extern "C" {

int omp_fea_pressure_follower_add(OmpSys* s, const int* tri_nodes, int n_tris, double p_scale, int fn_id) {
    OMP_TRY
    if (!s || !tri_nodes || n_tris < 0)
        throw std::runtime_error("invalid follower pressure arguments");
    if (n_tris == 0)
        return 0;
    auto fun = s->Fn(fn_id);
    auto container = s->Loads();
    int added = 0;
    for (int t = 0; t < n_tris; ++t) {
        const int ids[3] = {tri_nodes[3 * t], tri_nodes[3 * t + 1], tri_nodes[3 * t + 2]};
        std::shared_ptr<ChNodeFEAxyz> ns[3];
        for (int a = 0; a < 3; ++a) {
            if (ids[a] < 0 || ids[a] >= (int)s->nodes.size())
                throw std::runtime_error("invalid node id in follower pressure triangle");
            ns[a] = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[ids[a]]);
            if (!ns[a])
                throw std::runtime_error("follower pressure requires ChNodeFEAxyz surface nodes");
        }
        if (ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0])
            continue;
        auto load = chrono_types::make_shared<OmpLoadFollowerPressure>(s, ns[0], ns[1], ns[2], p_scale, fun);
        container->Add(load);
        for (int a = 0; a < 3; ++a)
            s->loaded_nodes.insert(ids[a]);
        ++added;
    }
    return added;
    OMP_CATCH(-1)
}

// one load function for all external nodal loads of a co-simulation: forces add to the other nodal loads; torques

}  // extern "C"

static void ExtLoadFn(OmpSys* s) {
    if (s->ext_force_fn)
        return;
    s->ext_force_fn = true;
    s->loads_fn.push_back([s](double) {
        if (s->node_kinds.size() < s->nodes.size())
            s->SyncNodeKinds();
        for (auto& e : s->ext_force) {
            const int id = e.first;
            if (id < 0 || id >= (int)s->nodes.size())
                continue;
            switch (s->node_kinds[(size_t)id]) {
                case omp::NodeKind::XyzRot: {
                    auto* nr = static_cast<ChNodeFEAxyzrot*>(s->nodes[id].get());
                    nr->SetForce(nr->GetForce() + e.second);
                    break;
                }
                case omp::NodeKind::Xyz: {
                    auto* nx = static_cast<ChNodeFEAxyz*>(s->nodes[id].get());
                    nx->SetForce(nx->GetForce() + e.second);
                    break;
                }
                default:
                    break;
            }
        }
        for (auto& e : s->ext_torque) {
            const int id = e.first;
            if (id >= 0 && id < (int)s->nodes.size() && s->node_kinds[(size_t)id] == omp::NodeKind::XyzRot) {
                auto* nr = static_cast<ChNodeFEAxyzrot*>(s->nodes[id].get());
                nr->SetTorque(nr->GetRot().RotateBack(e.second));
            }
        }
    });
}

extern "C" {

void omp_nodes_state(OmpSys* s, const int* ids, int n, double* out) {
    if (!out || n <= 0)
        return;
    for (int i = 0; i < n; i++) {
        double* o = out + 13 * i;
        std::fill(o, o + 13, 0.0);
        o[6] = 1.0;
    }
    if (!s || !ids)
        return;
    omp_guarded(s, [&]() {
        if (s->node_kinds.size() < s->nodes.size())
            s->SyncNodeKinds();
        const int total = (int)s->nodes.size();
        for (int i = 0; i < n; i++) {
            const int id = ids[i];
            if (id < 0 || id >= total)
                continue;
            double* o = out + 13 * i;
            ChVector3d p(0, 0, 0), v(0, 0, 0);
            switch (s->node_kinds[(size_t)id]) {
                case omp::NodeKind::XyzRot: {
                    auto* nr = static_cast<ChNodeFEAxyzrot*>(s->nodes[id].get());
                    p = nr->GetPos();
                    v = nr->GetPosDt();
                    auto q = nr->GetRot();
                    auto w = nr->GetAngVelParent();
                    o[6] = q.e0();
                    o[7] = q.e1();
                    o[8] = q.e2();
                    o[9] = q.e3();
                    o[10] = w.x();
                    o[11] = w.y();
                    o[12] = w.z();
                    break;
                }
                case omp::NodeKind::Xyz: {
                    auto* nx = static_cast<ChNodeFEAxyz*>(s->nodes[id].get());
                    p = nx->GetPos();
                    v = nx->GetPosDt();
                    break;
                }
                case omp::NodeKind::XyzP: {
                    p = static_cast<ChNodeFEAxyzP*>(s->nodes[id].get())->GetPos();
                    break;
                }
                case omp::NodeKind::Other:
                    break;
            }
            o[0] = p.x();
            o[1] = p.y();
            o[2] = p.z();
            o[3] = v.x();
            o[4] = v.y();
            o[5] = v.z();
        }
    });
}

int omp_nodes_ext_force(OmpSys* s, const int* ids, int n, const double* f) {
    OMP_TRY
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id");
        auto& nb = s->nodes[id];
        if (!std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb) && !std::dynamic_pointer_cast<ChNodeFEAxyz>(nb))
            throw std::runtime_error("fluid loads need nodes with a position degree of freedom");
        s->ext_force[id] = ChVector3d(f[3 * i], f[3 * i + 1], f[3 * i + 2]);
        s->loaded_nodes.insert(id);
    }
    ExtLoadFn(s);
    return 0;
    OMP_CATCH(-1)
}

int omp_nodes_ext_torque(OmpSys* s, const int* ids, int n, const double* t) {
    OMP_TRY
    int count = 0;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id");
        if (!std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[id]))
            continue;
        s->ext_torque[id] = ChVector3d(t[3 * i], t[3 * i + 1], t[3 * i + 2]);
        count++;
    }
    ExtLoadFn(s);
    return count;
    OMP_CATCH(-1)
}

int omp_node_scalar_bc(OmpSys* s, int node, int fixed, double v, int fn) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(s->nodes[node]);
    if (!np)
        throw std::runtime_error("scalar boundary conditions need a scalar-field part (Tetra 4_P)");
    auto fun = s->Fn(fn);
    if (fixed) {
        np->SetFixed(true);
        np->SetFieldVal(v * fun->GetVal(0));
        s->prestep.push_back([np, fun, v](double t) { np->SetFieldVal(v * fun->GetVal(t)); });
    } else {
        s->loads_fn.push_back([np, fun, v](double t) { np->SetLoad(np->GetLoad() + v * fun->GetVal(t)); });
        s->loaded_nodes.insert(node);
    }
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

// ---------------------------------------------------------------------------- electrostatics / electro-quasistatics

// Backward difference of a time function between the last two distinct times it was sampled at. The loads and
// presteps run once per step at the end time of the step (ApplyTimeLoads(t + h)), and again at an unchanged time
// (static analysis, initialization). At a repeated time the value is read again, since the function may have been
// changed in between (a constant set from outside), and the rate is taken over the same interval as before.
struct OmpRateSampler {
    std::shared_ptr<ChFunction> fun;
    double scale = 1;
    bool init = false;
    double tp = 0, gp = 0, tc = 0, gc = 0;
    // value at t; rate (dvalue/dt over the last interval) in *rate
    double Sample(double t, double* rate) {
        if (!init) {
            init = true;
            tc = tp = t;
            gc = gp = scale * fun->GetVal(t);
        } else if (t != tc) {
            tp = tc;
            gp = gc;
            tc = t;
            gc = scale * fun->GetVal(t);
        } else {
            gc = scale * fun->GetVal(t);
            if (tc == tp)
                gp = gc;
        }
        *rate = tc > tp ? (gc - gp) / (tc - tp) : 0.0;
        return gc;
    }
};

extern "C" {

int omp_scalar_part_materials(OmpSys* s, int part, const double* eps, const double* sigma, int nelem, int mode) {
    OMP_TRY
    if (part < 0 || part >= (int)s->parts.size())
        throw std::runtime_error("invalid part id");
    auto& elems = s->parts[part].elems;
    if (nelem != (int)elems.size())
        throw std::runtime_error("material list does not match the elements of the part");
    // one material per distinct (eps, sigma) pair
    std::map<std::pair<double, double>, std::shared_ptr<ChContinuumPoisson3D>> mats;
    for (int e = 0; e < nelem; e++) {
        auto el = std::dynamic_pointer_cast<ChElementTetraCorot_4_P>(elems[e]);
        if (!el)
            throw std::runtime_error("materials per element need a scalar-field part (Tetra 4_P)");
        double sg = mode == 1 ? sigma[e] : 0.0;
        auto key = std::make_pair(eps[e], sg);
        auto it = mats.find(key);
        if (it == mats.end()) {
            std::shared_ptr<ChContinuumPoisson3D> m;
            if (mode == 1) {
                auto cd = chrono_types::make_shared<ChContinuumConductiveDielectric>();
                cd->SetPermittivity(eps[e]);
                cd->SetConductivity(sg);
                m = cd;
            } else {
                auto em = chrono_types::make_shared<ChContinuumElectrostatics>();
                em->SetPermittivity(eps[e]);
                m = em;
            }
            it = mats.emplace(key, m).first;
        }
        el->SetMaterial(it->second);
    }
    return (int)mats.size();
    OMP_CATCH(-1)
}

int omp_nodes_set_field(OmpSys* s, int first, int count, const double* v) {
    OMP_TRY
    int n_set = 0;
    for (int i = 0; i < count; i++) {
        int n = first + i;
        if (n < 0 || n >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id");
        if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(s->nodes[n])) {
            np->SetFieldVal(v[i]);
            np->SetFieldValDt(0);
            n_set++;
        }
    }
    return n_set;
    OMP_CATCH(-1)
}

int omp_node_potential_bc(OmpSys* s, int node, double v, int fn) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(s->nodes[node]);
    if (!np)
        throw std::runtime_error("an electric potential needs a scalar-field part (Tetra 4_P)");
    auto smp = std::make_shared<OmpRateSampler>();
    smp->fun = s->Fn(fn);
    smp->scale = v;
    np->SetFixed(true);
    np->SetFieldVal(v * smp->fun->GetVal(0));
    np->SetFieldValDt(0);
    // the rate term of a conductive dielectric couples the free nodes to the rate of the fixed ones: a backward
    // difference keeps the charge moved by a step of the potential
    s->prestep.push_back([np, smp](double t) {
        double rate;
        np->SetFieldVal(smp->Sample(t, &rate));
        np->SetFieldValDt(rate);
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_node_scalar_rate_load(OmpSys* s, int node, double q, int fn) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(s->nodes[node]);
    if (!np)
        throw std::runtime_error("a charge injection needs a scalar-field part (Tetra 4_P)");
    auto smp = std::make_shared<OmpRateSampler>();
    smp->fun = s->Fn(fn);
    smp->scale = q;
    s->loads_fn.push_back([np, smp](double t) {
        double rate;
        smp->Sample(t, &rate);
        np->SetLoad(np->GetLoad() + rate);
    });
    s->loaded_nodes.insert(node);
    return 0;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- multiphysics FEA

int omp_mp_part_add(OmpSys* s, int mode, int etype, const double* xyz, int nnodes, const int* conn, int nelem,
                    const double mat[8]) {
    OMP_TRY
    s->plasticity_checked = false;
    MpSolid ms;
    ms.mode = mode;
    ms.etype = etype;
    double rho = mat[0], E = mat[1], nu = mat[2], k = mat[3], c = mat[4], alpha = mat[5], T0 = mat[6];
    bool grav = mat[7] > 0.5;
    if (mode == 0) {
        ms.tf = chrono_types::make_shared<ChFieldTemperature>();
        s->sys.Add(ms.tf);
        auto model = chrono_types::make_shared<ChFEModelThermal>(ms.tf);
        auto m = chrono_types::make_shared<ChMaterial3DThermalLinear>();
        m->SetDensity(rho);
        m->SetThermalConductivity(k);
        m->SetSpecificHeatCapacity(c);
        model->material = m;
        ms.model = model;
    } else if (mode == 1) {
        ms.tf = chrono_types::make_shared<ChFieldTemperature>();
        ms.df = chrono_types::make_shared<ChFieldDisplacement3D>();
        s->sys.Add(ms.tf);
        s->sys.Add(ms.df);
        auto model = chrono_types::make_shared<ChFEModelThermoDeformation>(ms.tf, ms.df);
        auto st = std::dynamic_pointer_cast<ChMaterial3DStressStVenant>(model->material_thermalstress->material_stress);
        auto th = std::dynamic_pointer_cast<ChMaterial3DThermalLinear>(model->material_thermalstress->material_thermal);
        if (st) {
            st->SetYoungModulus(E);
            st->SetPoissonRatio(nu);
        }
        if (th) {
            th->SetThermalConductivity(k);
            th->SetSpecificHeatCapacity(c);
        }
        model->material_thermalstress->SetDensity(rho);
        model->material_thermalstress->SetThermalExpansionCoefficient(alpha);
        model->material_thermalstress->SetRestTemperature(T0);  // stress-free at the initial temperature
        // Chrono's default gravity argument is (0, -9.81, 0): pass the system's own
        model->SetAutomaticGravity(grav, s->sys.GetGravitationalAcceleration());
        ms.model = model;
    } else {
        ms.df = chrono_types::make_shared<ChFieldDisplacement3D>();
        s->sys.Add(ms.df);
        auto model = chrono_types::make_shared<ChFEModelDeformation>(ms.df);
        if (mode == 3) {
            auto m = chrono_types::make_shared<ChMaterial3DStressNeoHookean>();
            m->SetDensity(rho);
            m->SetYoungModulus(E);
            m->SetPoissonRatio(nu);
            model->material = m;
            ms.hyperelastic = true;
        } else {
            auto m = chrono_types::make_shared<ChMaterial3DStressStVenant>();
            m->SetDensity(rho);
            m->SetYoungModulus(E);
            m->SetPoissonRatio(nu);
            model->material = m;
        }
        model->SetAutomaticGravity(grav, s->sys.GetGravitationalAcceleration());
        ms.model = model;
    }
    s->sys.Add(ms.model);
    for (int i = 0; i < nnodes; i++) {
        auto nd = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        nd->Set(ChVector3d(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]));
        ms.nodes.push_back(nd);
    }
    int npe = etype == 0 ? 4 : 8;
    for (int e = 0; e < nelem; e++) {
        auto N = [&](int k) { return ms.nodes[conn[e * npe + k]]; };
        if (etype == 0) {
            auto el = chrono_types::make_shared<ChFieldElementTetrahedron4>();
            // ChFieldElementTetrahedron4 integrates with det J = (x1 − x4)·((x2 − x4)×(x3 − x4)) unsigned-checked: a
            // tetrahedron of the opposite orientation gets negative mass, stiffness and volume loads (point loads and
            // surface fluxes then act reversed). Order the nodes so that det J > 0.
            ChVector3d p0 = *N(0), p1 = *N(1), p2 = *N(2), p3 = *N(3);
            if (Vdot(p0 - p3, Vcross(p1 - p3, p2 - p3)) < 0)
                el->SetNodes(N(0), N(2), N(1), N(3));
            else
                el->SetNodes(N(0), N(1), N(2), N(3));
            ms.elems.push_back(el);
        } else {
            auto el = chrono_types::make_shared<ChFieldElementHexahedron8>();
            el->SetNodes({N(0), N(1), N(2), N(3), N(4), N(5), N(6), N(7)});
            ms.elems.push_back(el);
        }
        ms.model->AddElement(ms.elems.back());
    }
    for (auto& nd : ms.nodes)
        for (int f = 0; f < ms.model->GetNumFields(); ++f)
            ms.model->GetField(f)->AddNode(nd);
    if (ms.tf)
        for (auto& nd : ms.nodes)
            ms.tf->NodeData(nd).T() = T0;
    s->mp.push_back(std::move(ms));
    return (int)s->mp.size() - 1;
    OMP_CATCH(-1)
}

int omp_mp_nodes_bc(OmpSys* s, int solid, const int* nodes, int n, int type, double v, int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> list;
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node in multiphysics boundary condition");
        list.push_back(ms.nodes[nodes[i]]);
    }
    switch (type) {
        case 0:
            if (!ms.df)
                throw std::runtime_error("this part has no displacement field (thermal only)");
            for (auto& nd : list)
                ms.df->NodeData(nd).SetFixed(true);
            break;
        case 1: {
            if (!ms.tf)
                throw std::runtime_error("this part has no temperature field");
            auto fun = s->Fn(fn, 1.0);
            auto tf = ms.tf;
            for (auto& nd : list) {
                tf->NodeData(nd).SetFixed(true);
                tf->NodeData(nd).T() = v * fun->GetVal(0);
            }
            s->prestep.push_back([tf, list, fun, v](double t) {
                for (auto& nd : list)
                    tf->NodeData(nd).T() = v * fun->GetVal(t);
            });
            break;
        }
        case 2: {
            if (!ms.df)
                throw std::runtime_error("this part has no displacement field (thermal only)");
            auto b = s->Body((int)v);
            for (auto& nd : list) {
                auto l = chrono_types::make_shared<ChLinkFieldFrame>();
                l->Initialize(nd, ms.df, b);
                s->sys.Add(l);
            }
            break;
        }
        default:
            throw std::runtime_error("unknown multiphysics node condition");
    }
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

// Lightweight ChLoadable adapter wrapping one node of a multiphysics ChFieldDisplacement3D so
// ChLoadCustomMultiple can apply follower pressure with exact analytical load-stiffness tangent.
class OmpMpNodeLoadable : public ChLoadable {
  public:
    OmpMpNodeLoadable(std::shared_ptr<ChFieldDisplacement3D> df, std::shared_ptr<ChNodeFEAfieldXYZ> nd)
        : m_df(std::move(df)), m_nd(std::move(nd)) {}

    ChVector3d GetPos() const { return m_df->NodeData(m_nd).GetPos(); }

    virtual unsigned int GetLoadableNumCoordsPosLevel() override { return 3; }
    virtual unsigned int GetLoadableNumCoordsVelLevel() override { return 3; }

    virtual void LoadableGetStateBlockPosLevel(int block_offset, ChState& mD) override {
        mD.segment(block_offset, 3) = m_df->GetNodeDataPointer(m_nd)->State();
    }
    virtual void LoadableGetStateBlockVelLevel(int block_offset, ChStateDelta& mD) override {
        mD.segment(block_offset, 3) = m_df->GetNodeDataPointer(m_nd)->StateDt();
    }
    virtual void LoadableStateIncrement(const unsigned int off_x,
                                        ChState& x_new,
                                        const ChState& x,
                                        const unsigned int off_v,
                                        const ChStateDelta& Dv) override {
        m_df->GetNodeDataPointer(m_nd)->DataIntStateIncrement(off_x, x_new, x, off_v, Dv);
    }
    virtual unsigned int GetNumFieldCoords() override { return 3; }
    virtual unsigned int GetNumSubBlocks() override { return 1; }
    virtual unsigned int GetSubBlockOffset(unsigned int /*nblock*/) override {
        return m_df->GetNodeDataPointer(m_nd)->DataGetOffsetVelLevel();
    }
    virtual unsigned int GetSubBlockSize(unsigned int /*nblock*/) override { return 3; }
    virtual bool IsSubBlockActive(unsigned int /*nblock*/) const override {
        return !m_df->GetNodeDataPointer(m_nd)->IsFixed();
    }
    virtual void LoadableGetVariables(std::vector<ChVariables*>& mvars) override {
        mvars.push_back(&m_df->GetNodeDataPointer(m_nd)->GetVariable());
    }

  private:
    std::shared_ptr<ChFieldDisplacement3D> m_df;
    std::shared_ptr<ChNodeFEAfieldXYZ> m_nd;
};

// Follower pressure over a single deformed multiphysics FE surface triangle (n0, n1, n2):
//   f_a = (1/6) * p_eff(t) * (x1 - x0) x (x2 - x0),   a = 0, 1, 2
// with p_eff(t) = p_scale * load_scale * fn(t) and exact load-stiffness Jacobian K_{a,b} = -df_a / dx_b:
//   K_{a,0} = c * S(x1 - x2),  K_{a,1} = c * S(x2 - x0),  K_{a,2} = c * S(x0 - x1),  c = p_eff / 6.
class OmpLoadMpFollowerPressure : public ChLoadCustomMultiple {
  public:
    OmpLoadMpFollowerPressure(const OmpSys* sys_ptr,
                              std::shared_ptr<OmpMpNodeLoadable> n0,
                              std::shared_ptr<OmpMpNodeLoadable> n1,
                              std::shared_ptr<OmpMpNodeLoadable> n2,
                              double p_scale,
                              std::shared_ptr<ChFunction> fn)
        : ChLoadCustomMultiple(n0, n1, n2), m_sys(sys_ptr), m_p_scale(p_scale), m_fn(std::move(fn)) {}

    virtual OmpLoadMpFollowerPressure* Clone() const override { return new OmpLoadMpFollowerPressure(*this); }

    virtual bool IsStiff() override { return true; }

    void ReadPositions(ChState* state_x, ChVector3d x[3]) const {
        for (int a = 0; a < 3; ++a) {
            if (state_x) {
                const int o = 3 * a;
                x[a] = ChVector3d((*state_x)(o), (*state_x)(o + 1), (*state_x)(o + 2));
            } else {
                x[a] = static_cast<const OmpMpNodeLoadable*>(loadables[a].get())->GetPos();
            }
        }
    }

    double EffectiveC() const {
        const double t = m_sys ? m_sys->sys.GetChTime() : 0.0;
        const double ls = m_sys ? m_sys->load_scale : 1.0;
        const double fv = m_fn ? m_fn->GetVal(t) : 1.0;
        return (m_p_scale * ls * fv) / 6.0;
    }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* /*state_w*/) override {
        ChVector3d x[3];
        ReadPositions(state_x, x);
        const double c = EffectiveC();
        const ChVector3d fa = ((x[1] - x[0]) % (x[2] - x[0])) * c;
        load_Q.setZero();
        for (int a = 0; a < 3; ++a)
            load_Q.segment(3 * a, 3) = fa.eigen();
    }

    virtual void ComputeJacobian(ChState* state_x, ChStateDelta* /*state_w*/) override {
        if (!m_jacobians)
            return;
        ChVector3d x[3];
        ReadPositions(state_x, x);
        const double c = EffectiveC();
        const ChVector3d e1 = x[1] - x[0];
        const ChVector3d e2 = x[2] - x[0];
        const ChVector3d fa = (e1 % e2) * c;
        load_Q.setZero();
        for (int a = 0; a < 3; ++a)
            load_Q.segment(3 * a, 3) = fa.eigen();
        const Eigen::Matrix3d K0 = c * OmpLoadFollowerPressure::Skew(x[1] - x[2]);
        const Eigen::Matrix3d K1 = c * OmpLoadFollowerPressure::Skew(e2);
        const Eigen::Matrix3d K2 = -c * OmpLoadFollowerPressure::Skew(e1);
        m_jacobians->K.setZero(9, 9);
        m_jacobians->R.setZero(9, 9);
        m_jacobians->M.setZero(9, 9);
        for (int a = 0; a < 3; ++a) {
            const int ro = 3 * a;
            m_jacobians->K.block<3, 3>(ro, 0) = K0;
            m_jacobians->K.block<3, 3>(ro, 3) = K1;
            m_jacobians->K.block<3, 3>(ro, 6) = K2;
        }
    }

  private:
    const OmpSys* m_sys;
    double m_p_scale;
    std::shared_ptr<ChFunction> m_fn;
};

extern "C" {

int omp_mp_pressure_follower_add(OmpSys* s, int solid, const int* tri_nodes, int n_tris, double p_scale, int fn_id) {
    OMP_TRY
    if (!s || !tri_nodes || n_tris < 0)
        throw std::runtime_error("invalid multiphysics follower pressure arguments");
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("follower pressure requires a displacement field (thermal-only part)");
    if (n_tris == 0)
        return 0;
    auto fun = s->Fn(fn_id);
    auto container = s->Loads();
    std::unordered_map<int, std::shared_ptr<OmpMpNodeLoadable>> adapters;
    auto get_ld = [&](int nid) -> std::shared_ptr<OmpMpNodeLoadable> {
        if (nid < 0 || nid >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node id in multiphysics follower pressure triangle");
        auto it = adapters.find(nid);
        if (it != adapters.end())
            return it->second;
        auto ld = chrono_types::make_shared<OmpMpNodeLoadable>(ms.df, ms.nodes[nid]);
        adapters.emplace(nid, ld);
        return ld;
    };
    int added = 0;
    for (int t = 0; t < n_tris; ++t) {
        const int ids[3] = {tri_nodes[3 * t], tri_nodes[3 * t + 1], tri_nodes[3 * t + 2]};
        if (ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0])
            continue;
        auto load = chrono_types::make_shared<OmpLoadMpFollowerPressure>(
            s, get_ld(ids[0]), get_ld(ids[1]), get_ld(ids[2]), p_scale, fun);
        container->Add(load);
        for (int a = 0; a < 3; ++a)
            ms.loaded.insert(ids[a]);
        ++added;
    }
    return added;
    OMP_CATCH(-1)
}

int omp_mp_node_load(OmpSys* s, int solid, int node, const double f[3], int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("forces need a displacement field (thermal-only part)");
    if (node < 0 || node >= (int)ms.nodes.size())
        throw std::runtime_error("invalid node");
    auto nd = ms.nodes[node];
    auto df = ms.df;
    auto fun = s->Fn(fn);
    ChVector3d F = V(f);
    ms.loaded.insert(node);
    s->loads_fn.push_back([s, df, nd, fun, F](double t) {
        auto& d = df->NodeData(nd);
        d.SetLoad(d.GetLoad() + F * (s->load_scale * fun->GetVal(t)));
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_faces_bc(OmpSys* s, int solid, const int* elems, const int* corners, int nf, int ncorner, int type,
                    const double* p, int np, int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.tf)
        throw std::runtime_error("heat loads need a temperature field");
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto fun = s->Fn(fn, 0.0);
    auto lc = s->Loads();
    for (int f = 0; f < nf; f++) {
        int e = elems[f];
        if (e < 0 || e >= (int)ms.elems.size())
            throw std::runtime_error("invalid element in face load");
        std::set<std::shared_ptr<ChNodeFEAbase>> want;
        for (int k = 0; k < ncorner; k++)
            want.insert(ms.nodes[corners[f * ncorner + k]]);
        std::shared_ptr<ChFieldElementSurface> face;
        if (ms.etype == 0) {
            auto el = std::static_pointer_cast<ChFieldElementTetrahedron4>(ms.elems[e]);
            for (int id = 0; id < 4 && !face; id++) {
                auto fc = chrono_types::make_shared<ChFieldTetrahedron4Face>(el, (char)id);
                std::set<std::shared_ptr<ChNodeFEAbase>> got;
                for (unsigned int k = 0; k < fc->GetNumNodes(); k++)
                    got.insert(fc->GetNode(k));
                if (got == want)
                    face = fc;
            }
        } else {
            auto el = std::static_pointer_cast<ChFieldElementHexahedron8>(ms.elems[e]);
            for (int id = 0; id < 6 && !face; id++) {
                auto fc = chrono_types::make_shared<ChFieldHexahedron8Face>(el, (char)id);
                std::set<std::shared_ptr<ChNodeFEAbase>> got;
                for (unsigned int k = 0; k < fc->GetNumNodes(); k++)
                    got.insert(fc->GetNode(k));
                if (got == want)
                    face = fc;
            }
        }
        if (!face)
            continue;
        auto lf = chrono_types::make_shared<ChFieldElementLoadableSurface>(face, ms.tf);
        if (type == 2) {
            auto l = chrono_types::make_shared<ChLoaderHeatFlux>(lf);
            l->SetSurfaceHeatFlux(fun->GetVal(0));
            s->prestep.push_back([l, fun](double t) { l->SetSurfaceHeatFlux(fun->GetVal(t)); });
            lc->Add(l);
        } else if (type == 3) {
            auto l = chrono_types::make_shared<ChLoaderHeatConvection>(lf, ms.tf);
            l->SetSurfaceConvectionCoeff(P(0));
            l->SetFluidTemperature(fun->GetVal(0));
            s->prestep.push_back([l, fun](double t) { l->SetFluidTemperature(fun->GetVal(t)); });
            lc->Add(l);
        } else if (type == 5) {
            auto l = chrono_types::make_shared<ChLoaderHeatRadiation>(lf, ms.tf);
            l->SetEnvironmentTemperature(fun->GetVal(0));
            l->SetSurfaceEmissivity(P(0, 1.0));
            s->prestep.push_back([l, fun](double t) { l->SetEnvironmentTemperature(fun->GetVal(t)); });
            lc->Add(l);
        } else {
            throw std::runtime_error("unknown face load type");
        }
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_volume_bc(OmpSys* s, int solid, const int* elems, int ne, int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.tf)
        throw std::runtime_error("heat sources need a temperature field");
    auto fun = s->Fn(fn, 0.0);
    auto lc = s->Loads();
    for (int i = 0; i < ne; i++) {
        if (elems[i] < 0 || elems[i] >= (int)ms.elems.size())
            continue;
        auto vol = std::dynamic_pointer_cast<ChFieldElementVolume>(ms.elems[elems[i]]);
        if (!vol)
            continue;
        auto lv = chrono_types::make_shared<ChFieldElementLoadableVolume>(vol, ms.tf);
        auto l = chrono_types::make_shared<ChLoaderHeatVolumetricSource>(lv);
        l->SetVolumeHeatFlux(fun->GetVal(0));
        s->prestep.push_back([l, fun](double t) { l->SetVolumeHeatFlux(fun->GetVal(t)); });
        lc->Add(l);
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_node_count(OmpSys* s, int solid) {
    if (!s)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        if (solid < 0 || solid >= (int)s->mp.size())
            return 0;
        return (int)s->mp[solid].nodes.size();
    });
}

void omp_mp_nodes_get(OmpSys* s, int solid, double* out) {
    if (!s || !out)
        return;
    omp_guarded(s, [&]() {
        if (solid < 0 || solid >= (int)s->mp.size())
            return;
        auto& ms = s->mp[solid];
        for (size_t i = 0; i < ms.nodes.size(); i++) {
            auto& nd = ms.nodes[i];
            ChVector3d p = *nd;
            if (ms.df)
                p = ms.df->NodeData(nd).GetPos();
            out[4 * i] = p.x();
            out[4 * i + 1] = p.y();
            out[4 * i + 2] = p.z();
            out[4 * i + 3] = ms.tf ? ms.tf->NodeData(nd).T() : 0.0;
        }
    });
}

int omp_mp_nodes_temp_subset(OmpSys* s, int mp_id, const int* indices, int count, double* out_temps) {
    if (!s || count < 0 || (count > 0 && (!indices || !out_temps)))
        return -1;
    if (count == 0)
        return 0;
    return omp_guarded(s, -1, [&]() -> int {
        if (mp_id < 0 || mp_id >= (int)s->mp.size())
            return -1;
        auto& ms = s->mp[mp_id];
        const int n_nodes = (int)ms.nodes.size();
        if (!ms.tf) {
            for (int i = 0; i < count; i++)
                out_temps[i] = 0.0;
            return 0;
        }
        for (int i = 0; i < count; i++) {
            const int idx = indices[i];
            out_temps[i] = (idx >= 0 && idx < n_nodes) ? ms.tf->NodeData(ms.nodes[idx]).T() : 0.0;
        }
        return 0;
    });
}


double omp_mp_volume(OmpSys* s, int solid, const int* elems, int ne) {
    try {
        auto& ms = GetMp(s, solid);
        double vol = 0;
        for (int i = 0; i < ne; i++) {
            if (elems[i] < 0 || elems[i] >= (int)ms.elems.size())
                continue;
            auto el = ms.elems[elems[i]];
            int order = el->GetQuadratureOrder();
            int np = el->GetNumMaterialPoints();
            ChMatrix33<> J;
            ChVector3d eta;
            double w;
            for (int k = 0; k < np; k++) {
                el->GetMaterialPointWeight(order, k, w, eta);
                vol += w * el->ComputeJ(eta, J);
            }
        }
        return vol;
    } catch (...) {
        return 0.0;
    }
}

}  // extern "C"

// ---------------------------------------------------------------------------- SPR nodal stresses, multiphysics BCs, centrifugal loads & init vel

namespace {

// Zienkiewicz-Zhu (1992) Superconvergent Patch Recovery (SPR) sample point in global coordinates.
struct SprSample {
    ChVector3d x;
    std::array<double, 6> s;  // global Voigt [sxx, syy, szz, sxy, syz, sxz] [Pa]
    double w = 1.0;
};

struct SprPatchPoly {
    bool valid = false;
    ChVector3d x0{0, 0, 0};
    double h = 1.0;
    Eigen::Matrix<double, 4, 6> c = Eigen::Matrix<double, 4, 6>::Zero();

    std::array<double, 6> Eval(const ChVector3d& x) const {
        const double inv_h = h > 1e-30 ? (1.0 / h) : 0.0;
        Eigen::Vector4d p(1.0, (x.x() - x0.x()) * inv_h, (x.y() - x0.y()) * inv_h, (x.z() - x0.z()) * inv_h);
        Eigen::Matrix<double, 1, 6> v = p.transpose() * c;
        return {v(0), v(1), v(2), v(3), v(4), v(5)};
    }
};

inline std::array<double, 6> RotateVoigtLocalToGlobal(const std::array<double, 6>& s_loc, const ChMatrix33<>& R) {
    ChMatrix33<> S;
    S(0, 0) = s_loc[0];
    S(1, 1) = s_loc[1];
    S(2, 2) = s_loc[2];
    S(0, 1) = S(1, 0) = s_loc[3];
    S(1, 2) = S(2, 1) = s_loc[4];
    S(0, 2) = S(2, 0) = s_loc[5];
    const ChMatrix33<> Sg = R * S * R.transpose();
    return Mat33ToVoigt(Sg);
}

inline std::array<double, 6> WeightedAvgSamples(const std::vector<int>& ids, const std::vector<SprSample>& all) {
    std::array<double, 6> sum{0, 0, 0, 0, 0, 0};
    double wsum = 0.0;
    for (int idx : ids) {
        const auto& sp = all[(size_t)idx];
        const double w = sp.w > 0.0 ? sp.w : 1.0;
        wsum += w;
        for (int c = 0; c < 6; ++c)
            sum[c] += w * sp.s[c];
    }
    if (wsum > 0.0) {
        const double inv = 1.0 / wsum;
        for (int c = 0; c < 6; ++c)
            sum[c] *= inv;
    }
    return sum;
}

// Fits linear basis [1, (x-x0)/h, (y-y0)/h, (z-z0)/h] via 4x4 LDLT normal equations.
// Returns false if fewer than 4 points or rank-deficient (caller applies Tikhonov / weighted average fallback).
bool FitSprPatch(const ChVector3d& x0,
                 const std::vector<int>& ids,
                 const std::vector<SprSample>& all,
                 SprPatchPoly& out) {
    out.valid = false;
    out.x0 = x0;
    if (ids.size() < 4)
        return false;
    double h = 0.0;
    double wsum = 0.0;
    for (int idx : ids) {
        const auto& sp = all[(size_t)idx];
        h = std::max(h, (sp.x - x0).Length());
        wsum += sp.w > 0.0 ? sp.w : 1.0;
    }
    if (!(h > 1e-18) || !(wsum > 0.0))
        return false;
    const double inv_h = 1.0 / h;
    const double inv_w = 1.0 / wsum;
    Eigen::Matrix4d A = Eigen::Matrix4d::Zero();
    Eigen::Matrix<double, 4, 6> B = Eigen::Matrix<double, 4, 6>::Zero();
    for (int idx : ids) {
        const auto& sp = all[(size_t)idx];
        const double w = (sp.w > 0.0 ? sp.w : 1.0) * inv_w;
        const Eigen::Vector4d p(1.0, (sp.x.x() - x0.x()) * inv_h, (sp.x.y() - x0.y()) * inv_h,
                                (sp.x.z() - x0.z()) * inv_h);
        A.noalias() += w * (p * p.transpose());
        Eigen::Matrix<double, 1, 6> sv;
        sv << sp.s[0], sp.s[1], sp.s[2], sp.s[3], sp.s[4], sp.s[5];
        B.noalias() += (w * p) * sv;
    }
    Eigen::LDLT<Eigen::Matrix4d> ldlt(A);
    if (ldlt.info() != Eigen::Success)
        return false;
    const Eigen::Vector4d d = ldlt.vectorD();
    const double dmax = d.maxCoeff();
    const double dmin = d.minCoeff();
    if (!(dmax > 0.0) || !(dmin > 1e-6 * dmax)) {
        // Tikhonov regularization fallback keeps stable fit for mildly near-degenerate patches.
        Eigen::Matrix4d Ar = A;
        Ar.diagonal().array() += 1e-6 * std::max(dmax, 1.0);
        Eigen::LDLT<Eigen::Matrix4d> ldlt_r(Ar);
        if (ldlt_r.info() != Eigen::Success || ldlt_r.vectorD().minCoeff() <= 0.0)
            return false;
        // Signal caller that the unregularized patch is rank-deficient so interior-patch borrowing
        // or volume-weighted averaging is preferred over extrapolated regularized slopes.
        return false;
    }
    out.h = h;
    out.c = ldlt.solve(B);
    out.valid = out.c.allFinite();
    return out.valid;
}

// Runs ZZ (1992) SPR across collected nodes, Gauss samples, incident element adjacency, and boundary flags.
std::vector<std::array<double, 6>> SolveSprRecovery(const std::vector<ChVector3d>& coords,
                                                    const std::vector<SprSample>& samples,
                                                    const std::vector<std::vector<int>>& node_samples,
                                                    const std::vector<std::vector<int>>& node_elems,
                                                    const std::vector<std::vector<int>>& elem_nodes,
                                                    const std::vector<uint8_t>& is_boundary) {
    const size_t nn = coords.size();
    std::vector<SprPatchPoly> patches(nn);
    std::vector<std::array<double, 6>> out(nn, {0, 0, 0, 0, 0, 0});

    // Phase 1: fit linear patches at interior nodes (and tentatively at boundary nodes for all-boundary meshes).
    for (size_t i = 0; i < nn; ++i) {
        if (!is_boundary[i]) {
            FitSprPatch(coords[i], node_samples[i], samples, patches[i]);
        }
    }
    bool any_interior_patch = false;
    for (size_t i = 0; i < nn; ++i)
        if (!is_boundary[i] && patches[i].valid)
            any_interior_patch = true;

    // Phase 2: evaluate nodal Cauchy stresses.
    for (size_t i = 0; i < nn; ++i) {
        if (!is_boundary[i]) {
            if (patches[i].valid) {
                out[i] = {patches[i].c(0, 0), patches[i].c(0, 1), patches[i].c(0, 2),
                          patches[i].c(0, 3), patches[i].c(0, 4), patches[i].c(0, 5)};
            } else {
                out[i] = WeightedAvgSamples(node_samples[i], samples);
            }
            continue;
        }
        // Boundary node: average evaluations from adjacent valid interior patches (Zienkiewicz & Zhu 1992).
        if (any_interior_patch) {
            std::set<int> seen_int;
            std::array<double, 6> acc{0, 0, 0, 0, 0, 0};
            int cnt = 0;
            for (int ei : node_elems[i]) {
                for (int nb : elem_nodes[(size_t)ei]) {
                    if (nb >= 0 && (size_t)nb < nn && !is_boundary[(size_t)nb] && patches[(size_t)nb].valid &&
                        seen_int.insert(nb).second) {
                        const auto sv = patches[(size_t)nb].Eval(coords[i]);
                        for (int c = 0; c < 6; ++c)
                            acc[c] += sv[c];
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) {
                const double inv = 1.0 / (double)cnt;
                for (int c = 0; c < 6; ++c)
                    out[i][c] = acc[c] * inv;
                continue;
            }
        }
        // Fallback when all vertices lie on the boundary (or no adjacent interior patch exists): own patch, else avg.
        SprPatchPoly self_patch;
        if (FitSprPatch(coords[i], node_samples[i], samples, self_patch)) {
            out[i] = {self_patch.c(0, 0), self_patch.c(0, 1), self_patch.c(0, 2),
                      self_patch.c(0, 3), self_patch.c(0, 4), self_patch.c(0, 5)};
        } else {
            out[i] = WeightedAvgSamples(node_samples[i], samples);
        }
    }
    return out;
}

void MarkBoundaryFromFaces(const std::vector<std::vector<int>>& elem_corner_nodes,
                           const std::vector<int>& corner_arity,
                           const std::vector<std::vector<int>>& elem_all_nodes,
                           size_t n_nodes,
                           std::vector<uint8_t>& is_boundary) {
    is_boundary.assign(n_nodes, 0);
    std::map<std::vector<int>, std::vector<int>> face_elems;
    static const int kTetFaces[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    static const int kHexFaces[6][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4},
                                        {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    for (size_t ei = 0; ei < elem_corner_nodes.size(); ++ei) {
        const auto& cn = elem_corner_nodes[ei];
        if (corner_arity[ei] == 4 && cn.size() >= 4) {
            for (int f = 0; f < 4; ++f) {
                std::vector<int> key = {cn[kTetFaces[f][0]], cn[kTetFaces[f][1]], cn[kTetFaces[f][2]]};
                std::sort(key.begin(), key.end());
                face_elems[key].push_back((int)ei);
            }
        } else if (corner_arity[ei] == 8 && cn.size() >= 8) {
            for (int f = 0; f < 6; ++f) {
                std::vector<int> key = {cn[kHexFaces[f][0]], cn[kHexFaces[f][1]], cn[kHexFaces[f][2]],
                                        cn[kHexFaces[f][3]]};
                std::sort(key.begin(), key.end());
                face_elems[key].push_back((int)ei);
            }
        } else {
            for (int nid : elem_all_nodes[ei])
                if (nid >= 0 && (size_t)nid < n_nodes)
                    is_boundary[(size_t)nid] = 1;
        }
    }
    for (const auto& kv : face_elems) {
        if (kv.second.size() == 1) {
            for (int nid : kv.first)
                if (nid >= 0 && (size_t)nid < n_nodes)
                    is_boundary[(size_t)nid] = 1;
            // Also mark midside nodes of boundary elements if only quadratic corner faces were keyed.
            const auto& an = elem_all_nodes[(size_t)kv.second[0]];
            const size_t n_corner = (size_t)corner_arity[(size_t)kv.second[0]];
            for (size_t k = n_corner; k < an.size(); ++k) {
                if (an[k] >= 0 && (size_t)an[k] < n_nodes)
                    is_boundary[(size_t)an[k]] = 1;
            }
        }
    }
}

bool CauchyFromF(const ChMatrix33<>& F, double E_mod, double nu, std::array<double, 6>& out) {
    const double detF = F.determinant();
    if (!std::isfinite(detF) || std::abs(detF) < 1e-12)
        return false;
    ChMatrix33<> I;
    I.setIdentity();
    const ChMatrix33<> E = 0.5 * (F.transpose() * F - I);
    const double mu = E_mod / (2.0 * (1.0 + nu));
    const double lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double trE = E(0, 0) + E(1, 1) + E(2, 2);
    const ChMatrix33<> S = lam * trE * I + (2.0 * mu) * E;
    const ChMatrix33<> sig = (1.0 / detF) * (F * S * F.transpose());
    out = Mat33ToVoigt(sig);
    return true;
}

// General homogeneous linear bilateral constraint over ChFieldDataPos3D nodes:
//   sum_i w_i * (x_i[axis] - x0_i[axis]) = 0
// Used for per-axis roller boundary conditions (1 node) and node-to-face displacement ties (1 slave + nw masters).
class OmpMpLinearConstraint : public ChLinkBase {
  public:
    struct Entry {
        std::shared_ptr<ChNodeFEAfieldXYZ> node;
        std::shared_ptr<ChFieldDisplacement3D> field;
        double weight = 0.0;
        double x0 = 0.0;
    };

    OmpMpLinearConstraint() : m_axis(0), m_react(0.0) {}
    OmpMpLinearConstraint(const OmpMpLinearConstraint& other)
        : ChLinkBase(other), m_axis(other.m_axis), m_entries(other.m_entries), m_react(other.m_react) {
        m_constraint = other.m_constraint;
    }
    OmpMpLinearConstraint* Clone() const override { return new OmpMpLinearConstraint(*this); }

    void Initialize(int axis, const std::vector<Entry>& raw_entries) {
        m_axis = axis;
        // Deduplicate entries sharing the same ChVariables* by summing weights.
        std::vector<Entry> merged;
        std::unordered_map<ChVariables*, size_t> seen;
        for (const auto& e : raw_entries) {
            if (!e.node || !e.field)
                continue;
            ChVariables* vp = &e.field->NodeData(e.node).GetVariable();
            auto it = seen.find(vp);
            if (it == seen.end()) {
                seen[vp] = merged.size();
                merged.push_back(e);
            } else {
                merged[it->second].weight += e.weight;
            }
        }
        m_entries.clear();
        std::vector<ChVariables*> vars;
        for (const auto& e : merged) {
            if (std::abs(e.weight) < 1e-15)
                continue;
            m_entries.push_back(e);
            vars.push_back(&e.field->NodeData(e.node).GetVariable());
        }
        if (m_entries.empty())
            throw std::runtime_error("linear multiphysics constraint has no nonzero terms");
        m_constraint.SetVariables(vars);
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 3u * (unsigned int)m_entries.size(); }
    unsigned int GetNumConstraintsBilateral() override { return 1; }

    double ViolationScalar() const {
        double res = 0.0;
        for (const auto& e : m_entries) {
            const ChVector3d p = e.field->NodeData(e.node).GetPos();
            res += e.weight * (p[m_axis] - e.x0);
        }
        return res;
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 1> c;
        c(0) = ViolationScalar();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }

    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override { L(off_L) = m_react; }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override { m_react = L(off_L); }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        m_constraint.AddJacobianTransposedTimesScalarInto(R, L(off_L) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        double cres = ViolationScalar() * c;
        if (do_clamp)
            cres = std::min(std::max(cres, -recovery_clamp), recovery_clamp);
        Qc(off_L) += cres;
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        m_constraint.SetLagrangeMultiplier(L(off_L));
        m_constraint.SetRightHandSide(Qc(off_L));
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        L(off_L) = m_constraint.GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        descriptor.InsertConstraint(&m_constraint);
    }
    void ConstraintsBiReset() override { m_constraint.SetRightHandSide(0.0); }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        double res = ViolationScalar() * factor;
        if (do_clamp)
            res = std::min(std::max(res, -recovery_clamp), recovery_clamp);
        m_constraint.SetRightHandSide(m_constraint.GetRightHandSide() + res);
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        for (size_t i = 0; i < m_entries.size(); ++i) {
            m_constraint.Get_Cq_N(i).setZero();
            m_constraint.Get_Cq_N(i)(m_axis) = m_entries[i].weight;
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        m_react = m_constraint.GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override {
        ChVector3d f(0, 0, 0);
        f[m_axis] = m_react;
        return {f, VNULL};
    }
    ChWrenchd GetReaction2() const override {
        ChVector3d f(0, 0, 0);
        f[m_axis] = -m_react;
        return {f, VNULL};
    }

    int m_axis;
    std::vector<Entry> m_entries;
    ChConstraintNgeneric m_constraint;
    double m_react;
};

// Multi-axis node-to-face tie constraint grouping 3 bilateral scalar constraints (X, Y, Z) into one ChLinkBase.
class OmpMpTieNodeFace : public ChLinkBase {
  public:
    struct Term {
        std::shared_ptr<ChNodeFEAfieldXYZ> node;
        std::shared_ptr<ChFieldDisplacement3D> field;
        double weight = 0.0;
        ChVector3d x0{0, 0, 0};
    };

    OmpMpTieNodeFace() : m_react(VNULL) {}
    OmpMpTieNodeFace(const OmpMpTieNodeFace& other)
        : ChLinkBase(other), m_terms(other.m_terms), m_react(other.m_react) {
        for (int a = 0; a < 3; ++a)
            m_c[a] = other.m_c[a];
    }
    OmpMpTieNodeFace* Clone() const override { return new OmpMpTieNodeFace(*this); }

    void Initialize(const std::vector<Term>& raw_terms) {
        std::vector<Term> merged;
        std::unordered_map<ChVariables*, size_t> seen;
        for (const auto& t : raw_terms) {
            if (!t.node || !t.field)
                continue;
            ChVariables* vp = &t.field->NodeData(t.node).GetVariable();
            auto it = seen.find(vp);
            if (it == seen.end()) {
                seen[vp] = merged.size();
                merged.push_back(t);
            } else {
                merged[it->second].weight += t.weight;
            }
        }
        m_terms.clear();
        std::vector<ChVariables*> vars;
        for (const auto& t : merged) {
            if (std::abs(t.weight) < 1e-15)
                continue;
            m_terms.push_back(t);
            vars.push_back(&t.field->NodeData(t.node).GetVariable());
        }
        if (m_terms.empty())
            throw std::runtime_error("tie node-face constraint has no nonzero terms");
        for (int a = 0; a < 3; ++a)
            m_c[a].SetVariables(vars);
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 3u * (unsigned int)m_terms.size(); }
    unsigned int GetNumConstraintsBilateral() override { return 3; }

    ChVector3d ViolationVec() const {
        ChVector3d res(0, 0, 0);
        for (const auto& t : m_terms)
            res += t.weight * (t.field->NodeData(t.node).GetPos() - t.x0);
        return res;
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 3> c;
        const ChVector3d r = ViolationVec();
        c << r.x(), r.y(), r.z();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        L.segment(off_L, 3) = m_react.eigen();
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        m_react = L.segment(off_L, 3);
    }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            m_c[a].AddJacobianTransposedTimesScalarInto(R, L(off_L + a) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * c;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            Qc(off_L + a) += r[a];
        }
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a) {
            m_c[a].SetLagrangeMultiplier(L(off_L + a));
            m_c[a].SetRightHandSide(Qc(off_L + a));
        }
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            L(off_L + a) = m_c[a].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            descriptor.InsertConstraint(&m_c[a]);
    }
    void ConstraintsBiReset() override {
        for (int a = 0; a < 3; ++a)
            m_c[a].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * factor;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            m_c[a].SetRightHandSide(m_c[a].GetRightHandSide() + r[a]);
        }
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        for (size_t i = 0; i < m_terms.size(); ++i) {
            for (int a = 0; a < 3; ++a) {
                m_c[a].Get_Cq_N(i).setZero();
                m_c[a].Get_Cq_N(i)(a) = m_terms[i].weight;
            }
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        for (int a = 0; a < 3; ++a)
            m_react[a] = m_c[a].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override { return {m_react, VNULL}; }
    ChWrenchd GetReaction2() const override { return {-m_react, VNULL}; }

    std::vector<Term> m_terms;
    ChConstraintNgeneric m_c[3];
    ChVector3d m_react;
};

struct MassEntry {
    int i;
    int j;
    double mij;
};

inline double ExtractMpDensity(const MpSolid& ms) {
    if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model))
        return td->material_thermalstress ? td->material_thermalstress->GetDensity() : 0.0;
    if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model))
        return d->material ? d->material->GetDensity() : 0.0;
    return 0.0;
}

inline ChVector3d RadialPerp(const ChVector3d& p, const ChVector3d& origin, const ChVector3d& unit_axis) {
    const ChVector3d d = p - origin;
    return d - unit_axis * Vdot(d, unit_axis);
}

// 5-point degree-3 Keast quadrature rule on the reference tetrahedron (z1, z2, z3, z4),
// exact for integrating N_i * N_j on linear edges and N_i * r_perp on quadratic Tet10.
struct TetQuadPt {
    double z1, z2, z3, z4, w;
};
const TetQuadPt kTet5Pts[5] = {
    {0.25, 0.25, 0.25, 0.25, -4.0 / 5.0},
    {0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 9.0 / 20.0},
    {1.0 / 6.0, 0.5, 1.0 / 6.0, 1.0 / 6.0, 9.0 / 20.0},
    {1.0 / 6.0, 1.0 / 6.0, 0.5, 1.0 / 6.0, 9.0 / 20.0},
    {1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5, 9.0 / 20.0},
};

}  // namespace

extern "C" {

int omp_part_nodal_stresses(OmpSys* s, int part, double* out_voigt6, double* out_coords3, int max_nodes) {
    if (!s || part < 0 || part >= (int)s->parts.size())
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        auto& p = s->parts[part];
        if (p.elems.empty())
            return 0;
        const bool ready = s->sys.IsInitialized();

        std::vector<std::shared_ptr<ChNodeFEAbase>> uniq_nodes;
        std::vector<ChVector3d> coords;
        std::unordered_map<ChNodeFEAbase*, int> nidx;
        auto get_nidx = [&](const std::shared_ptr<ChNodeFEAbase>& nb) -> int {
            if (!nb)
                return -1;
            auto it = nidx.find(nb.get());
            if (it != nidx.end())
                return it->second;
            const int id = (int)uniq_nodes.size();
            nidx[nb.get()] = id;
            uniq_nodes.push_back(nb);
            ChVector3d pos(0, 0, 0);
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
                pos = nr->GetPos();
            else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb))
                pos = nx->GetPos();
            else if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(nb))
                pos = np->GetPos();
            coords.push_back(pos);
            return id;
        };

        std::vector<SprSample> samples;
        std::vector<std::vector<int>> elem_all_nodes(p.elems.size());
        std::vector<std::vector<int>> elem_corner_nodes(p.elems.size());
        std::vector<std::pair<int, int>> elem_sample_range(p.elems.size(), {0, 0});
        std::vector<int> corner_arity(p.elems.size(), 0);

        constexpr double kG = 0.57735026918962576451;  // 1 / sqrt(3)
        static const double kTet10A = 0.58541019662496845446;
        static const double kTet10B = 0.13819660112501051518;
        static const double kTet10Pts[4][4] = {
            {kTet10A, kTet10B, kTet10B, kTet10B},
            {kTet10B, kTet10A, kTet10B, kTet10B},
            {kTet10B, kTet10B, kTet10A, kTet10B},
            {kTet10B, kTet10B, kTet10B, kTet10A},
        };

        for (size_t ei = 0; ei < p.elems.size(); ++ei) {
            const int s_begin = (int)samples.size();
            auto& el = p.elems[ei];
            if (auto t4 = std::dynamic_pointer_cast<ChElementTetraCorot_4>(el)) {
                corner_arity[ei] = 4;
                ChVector3d xavg(0, 0, 0);
                for (int k = 0; k < 4; ++k) {
                    const int id = get_nidx(t4->GetNode(k));
                    if (id < 0)
                        continue;
                    elem_all_nodes[ei].push_back(id);
                    elem_corner_nodes[ei].push_back(id);
                    xavg += coords[(size_t)id];
                }
                xavg *= 0.25;
                if (ready) {
                    const auto sl = StressTensorToVoigt(t4->GetStress());
                    const auto sg = RotateVoigtLocalToGlobal(sl, t4->Rotation());
                    samples.push_back({xavg, sg, std::max(std::abs(t4->GetVolume()), 1e-18)});
                }
            } else if (auto t10 = std::dynamic_pointer_cast<ChElementTetraCorot_10>(el)) {
                corner_arity[ei] = 4;
                for (int k = 0; k < 10; ++k) {
                    const int id = get_nidx(t10->GetNode(k));
                    if (id < 0)
                        continue;
                    elem_all_nodes[ei].push_back(id);
                    if (k < 4)
                        elem_corner_nodes[ei].push_back(id);
                }
                if (ready) {
                    const double wg = std::max(std::abs(t10->GetVolume()) * 0.25, 1e-18);
                    const ChMatrix33<> R = t10->Rotation();
                    ChElementTetraCorot_10::ShapeVector N;
                    for (int q = 0; q < 4; ++q) {
                        const double z1 = kTet10Pts[q][0], z2 = kTet10Pts[q][1], z3 = kTet10Pts[q][2],
                                     z4 = kTet10Pts[q][3];
                        t10->ShapeFunctions(N, z2, z3, z4);
                        ChVector3d xq(0, 0, 0);
                        for (int k = 0; k < 10; ++k) {
                            const int nid = elem_all_nodes[ei][(size_t)k];
                            if (nid >= 0)
                                xq += N(0, k) * coords[(size_t)nid];
                        }
                        const auto sg = RotateVoigtLocalToGlobal(StressTensorToVoigt(t10->GetStress(z1, z2, z3, z4)), R);
                        samples.push_back({xq, sg, wg});
                    }
                }
            } else if (auto h8 = std::dynamic_pointer_cast<ChElementHexaCorot_8>(el)) {
                corner_arity[ei] = 8;
                for (int k = 0; k < 8; ++k) {
                    const int id = get_nidx(h8->GetNode(k));
                    elem_all_nodes[ei].push_back(id);
                    elem_corner_nodes[ei].push_back(id);
                }
                if (ready) {
                    const double wg = std::max(std::abs(h8->GetVolume()) / 8.0, 1e-18);
                    const ChMatrix33<> R = h8->Rotation();
                    ChElementHexaCorot_8::ShapeVector N;
                    for (double xi : {-kG, kG})
                        for (double eta : {-kG, kG})
                            for (double zeta : {-kG, kG}) {
                                h8->ShapeFunctions(N, xi, eta, zeta);
                                ChVector3d xq(0, 0, 0);
                                for (int k = 0; k < 8; ++k) {
                                    const int nid = elem_all_nodes[ei][(size_t)k];
                                    if (nid >= 0)
                                        xq += N(0, k) * coords[(size_t)nid];
                                }
                                const auto sg =
                                    RotateVoigtLocalToGlobal(StressTensorToVoigt(h8->GetStress(xi, eta, zeta)), R);
                                samples.push_back({xq, sg, wg});
                            }
                }
            } else if (auto h20 = std::dynamic_pointer_cast<ChElementHexaCorot_20>(el)) {
                corner_arity[ei] = 8;
                for (int k = 0; k < 20; ++k) {
                    const int id = get_nidx(h20->GetNode(k));
                    elem_all_nodes[ei].push_back(id);
                    if (k < 8)
                        elem_corner_nodes[ei].push_back(id);
                }
                if (ready) {
                    const double wg = std::max(std::abs(h20->GetVolume()) / 8.0, 1e-18);
                    const ChMatrix33<> R = h20->Rotation();
                    ChElementHexaCorot_20::ShapeVector N;
                    for (double xi : {-kG, kG})
                        for (double eta : {-kG, kG})
                            for (double zeta : {-kG, kG}) {
                                h20->ShapeFunctions(N, xi, eta, zeta);
                                ChVector3d xq(0, 0, 0);
                                for (int k = 0; k < 20; ++k) {
                                    const int nid = elem_all_nodes[ei][(size_t)k];
                                    if (nid >= 0)
                                        xq += N(0, k) * coords[(size_t)nid];
                                }
                                const auto sg =
                                    RotateVoigtLocalToGlobal(StressTensorToVoigt(h20->GetStress(xi, eta, zeta)), R);
                                samples.push_back({xq, sg, wg});
                            }
                }
            } else if (auto h3813_9 = std::dynamic_pointer_cast<ChElementHexaANCF_3813_9>(el)) {
                corner_arity[ei] = 8;
                for (int k = 0; k < 8; ++k) {
                    const int id = get_nidx(h3813_9->GetNode(k));
                    elem_all_nodes[ei].push_back(id);
                    elem_corner_nodes[ei].push_back(id);
                }
                if (ready && h3813_9->GetMaterial()) {
                    ChMatrixNM<double, 11, 3> d0 = ChMatrixNM<double, 11, 3>::Zero();
                    ChMatrixNM<double, 11, 3> d = ChMatrixNM<double, 11, 3>::Zero();
                    for (int k = 0; k < 8; ++k) {
                        auto nk = std::static_pointer_cast<ChNodeFEAxyz>(h3813_9->GetNode(k));
                        const ChVector3d p0 = nk->GetX0(), pk = nk->GetPos();
                        d0.row(k) = p0.eigen().transpose();
                        d.row(k) = pk.eigen().transpose();
                    }
                    bool has_curv = false;
                    if (auto curv = std::dynamic_pointer_cast<ChNodeFEAcurv>(h3813_9->GetNode(8))) {
                        const ChVector3d rxx = curv->GetCurvatureXX(), ryy = curv->GetCurvatureYY(),
                                         rzz = curv->GetCurvatureZZ();
                        d.row(8) = rxx.eigen().transpose();
                        d.row(9) = ryy.eigen().transpose();
                        d.row(10) = rzz.eigen().transpose();
                        has_curv = (rxx.Length2() + ryy.Length2() + rzz.Length2()) > 1e-24;
                    }
                    const double E_mod = h3813_9->GetMaterial()->GetYoungModulus();
                    const double nu = h3813_9->GetMaterial()->GetPoissonRatio();
                    auto push_ancf = [&](double xi, double eta, double zeta) {
                        ChElementHexaANCF_3813_9::ShapeVector N, Nx, Ny, Nz;
                        h3813_9->ShapeFunctions(N, xi, eta, zeta);
                        h3813_9->ShapeFunctionsDerivativeX(Nx, xi, eta, zeta);
                        h3813_9->ShapeFunctionsDerivativeY(Ny, xi, eta, zeta);
                        h3813_9->ShapeFunctionsDerivativeZ(Nz, xi, eta, zeta);
                        ChMatrix33<> J0, J;
                        J0.col(0) = (Nx * d0).transpose();
                        J0.col(1) = (Ny * d0).transpose();
                        J0.col(2) = (Nz * d0).transpose();
                        J.col(0) = (Nx * d).transpose();
                        J.col(1) = (Ny * d).transpose();
                        J.col(2) = (Nz * d).transpose();
                        const double detJ0 = std::abs(J0.determinant());
                        if (detJ0 < 1e-18)
                            return;
                        std::array<double, 6> sg;
                        if (CauchyFromF(J * J0.inverse(), E_mod, nu, sg)) {
                            const Eigen::RowVector3d xr = N * d;
                            samples.push_back({ChVector3d(xr(0), xr(1), xr(2)), sg, detJ0});
                        }
                    };
                    if (has_curv) {
                        for (double xi : {-kG, kG})
                            for (double eta : {-kG, kG})
                                for (double zeta : {-kG, kG})
                                    push_ancf(xi, eta, zeta);
                    } else {
                        push_ancf(0.0, 0.0, 0.0);
                    }
                }
            } else {
                // Generic fallback (ANCF 3813, ANCF 3843, shells, beams): centroid sample from EvaluateSingleElementAll.
                const unsigned int nn_el = el->GetNumNodes();
                ChVector3d cpos(0, 0, 0);
                int cnt = 0;
                for (unsigned int k = 0; k < nn_el; ++k) {
                    const int id = get_nidx(el->GetNode(k));
                    if (id >= 0) {
                        elem_all_nodes[ei].push_back(id);
                        cpos += coords[(size_t)id];
                        ++cnt;
                    }
                }
                if (cnt > 0)
                    cpos /= (double)cnt;
                if (ready) {
                    ElemStressAccum acc;
                    EvaluateSingleElementAll(el, true, false, acc);
                    if (acc.has_sample)
                        samples.push_back({acc.has_crit_pos ? acc.crit_pos : cpos, acc.crit_tensor, 1.0});
                }
            }
            elem_sample_range[ei] = {s_begin, (int)samples.size()};
        }

        const int n_total = (int)uniq_nodes.size();
        if (n_total == 0)
            return 0;

        std::vector<std::vector<int>> node_samples((size_t)n_total);
        std::vector<std::vector<int>> node_elems((size_t)n_total);
        for (size_t ei = 0; ei < p.elems.size(); ++ei) {
            const int s0 = elem_sample_range[ei].first;
            const int s1 = elem_sample_range[ei].second;
            for (int nid : elem_all_nodes[ei]) {
                if (nid < 0 || nid >= n_total)
                    continue;
                node_elems[(size_t)nid].push_back((int)ei);
                for (int si = s0; si < s1; ++si)
                    node_samples[(size_t)nid].push_back(si);
            }
        }

        std::vector<uint8_t> is_boundary;
        MarkBoundaryFromFaces(elem_corner_nodes, corner_arity, elem_all_nodes, (size_t)n_total, is_boundary);
        const auto nodal =
            ready ? SolveSprRecovery(coords, samples, node_samples, node_elems, elem_all_nodes, is_boundary)
                  : std::vector<std::array<double, 6>>((size_t)n_total, {0, 0, 0, 0, 0, 0});

        if (max_nodes > 0) {
            const int nw = std::min(n_total, max_nodes);
            for (int i = 0; i < nw; ++i) {
                if (out_voigt6) {
                    for (int c = 0; c < 6; ++c)
                        out_voigt6[6 * i + c] = nodal[(size_t)i][(size_t)c];
                }
                if (out_coords3) {
                    out_coords3[3 * i + 0] = coords[(size_t)i].x();
                    out_coords3[3 * i + 1] = coords[(size_t)i].y();
                    out_coords3[3 * i + 2] = coords[(size_t)i].z();
                }
            }
        }
        return n_total;
    });
}

int omp_mp_nodal_stresses(OmpSys* s, int solid, double* out_voigt6, double* out_coords3, int max_nodes) {
    if (!s || solid < 0 || solid >= (int)s->mp.size())
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        auto& ms = s->mp[solid];
        const int n_total = (int)ms.nodes.size();
        if (n_total == 0)
            return 0;

        std::unordered_map<ChNodeFEAbase*, int> nidx;
        nidx.reserve(ms.nodes.size());
        std::vector<ChVector3d> coords((size_t)n_total, ChVector3d(0, 0, 0));
        for (int i = 0; i < n_total; ++i) {
            auto& nd = ms.nodes[(size_t)i];
            nidx[nd.get()] = i;
            coords[(size_t)i] = ms.df ? ms.df->NodeData(nd).GetPos() : static_cast<ChVector3d>(*nd);
        }

        const bool ready = s->sys.IsInitialized() && ms.df != nullptr;
        auto m_td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
        auto m_d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);

        std::vector<SprSample> samples;
        std::vector<std::vector<int>> elem_all_nodes(ms.elems.size());
        std::vector<std::vector<int>> elem_corner_nodes(ms.elems.size());
        std::vector<std::vector<int>> node_samples((size_t)n_total);
        std::vector<std::vector<int>> node_elems((size_t)n_total);
        std::vector<int> corner_arity(ms.elems.size(), 0);

        for (size_t ei = 0; ei < ms.elems.size(); ++ei) {
            auto& el = ms.elems[ei];
            const unsigned int nn = el->GetNumNodes();
            corner_arity[ei] = (ms.etype == 0) ? 4 : 8;
            for (unsigned int k = 0; k < nn; ++k) {
                auto it = nidx.find(el->GetNode(k).get());
                if (it == nidx.end())
                    continue;
                elem_all_nodes[ei].push_back(it->second);
                elem_corner_nodes[ei].push_back(it->second);
                node_elems[(size_t)it->second].push_back((int)ei);
            }
        }

        std::vector<uint8_t> is_boundary;
        MarkBoundaryFromFaces(elem_corner_nodes, corner_arity, elem_all_nodes, (size_t)n_total, is_boundary);
        bool any_interior = false;
        for (uint8_t b : is_boundary) {
            if (!b) {
                any_interior = true;
                break;
            }
        }

        for (size_t ei = 0; ei < ms.elems.size(); ++ei) {
            auto& el = ms.elems[ei];
            const unsigned int nn = el->GetNumNodes();
            if (!ready || (!m_td && !m_d))
                continue;
            ChVectorDynamic<> Fi;
            if (!MpElementLoads(ms, el, Fi))
                continue;
            const int order = el->GetQuadratureOrder();
            const int nq = el->GetNumMaterialPoints();
            ChMatrix33<> J;
            ChVector3d eta;
            ChRowVectorDynamic<> N;
            auto get_aux = [&](int q, ChMatrix33d& F, ChStressTensor<>& S_pk2) -> bool {
                if (m_td) {
                    const auto& aux = m_td->ElementData(el).matpoints_data_aux;
                    if (q < (int)aux.size()) {
                        F = aux[(size_t)q].F;
                        S_pk2 = aux[(size_t)q].S_pk2;
                        return true;
                    }
                } else if (m_d) {
                    const auto& aux = m_d->ElementData(el).matpoints_data_aux;
                    if (q < (int)aux.size()) {
                        F = aux[(size_t)q].F;
                        S_pk2 = aux[(size_t)q].S_pk2;
                        return true;
                    }
                }
                return false;
            };
            // For trilinear Hex8 meshes with interior nodes, collapse the 2x2x2 Gauss points to
            // their volume-weighted element centroid (Barlow 1976 superconvergent point) so
            // intra-element thermoelastic/bending sawtooth does not bias linear SPR extrapolation.
            // All-boundary thin plates keep the 8 Gauss points to preserve through-thickness gradients.
            const bool barlow_hex8 = (ms.etype == 1 && nq == 8 && any_interior);
            const int s0 = (int)samples.size();
            ChVector3d x_sum(0, 0, 0);
            std::array<double, 6> sig_sum{0, 0, 0, 0, 0, 0};
            double w_sum = 0.0;
            for (int q = 0; q < nq; ++q) {
                ChMatrix33d F;
                ChStressTensor<> S_pk2;
                if (!get_aux(q, F, S_pk2))
                    continue;
                const double detF = F.determinant();
                if (!std::isfinite(detF) || std::abs(detF) < 1e-12)
                    continue;
                ChMatrix33d S;
                S_pk2.ConvertToMatrix(S);
                const ChMatrix33d sig = (1.0 / detF) * F * S * F.transpose();
                double w = 1.0;
                el->GetMaterialPointWeight(order, q, w, eta);
                const double detJ = std::abs(el->ComputeJ(eta, J));
                el->ComputeN(eta, N);
                ChVector3d xq(0, 0, 0);
                for (unsigned int k = 0; k < nn && (int)k < N.size(); ++k) {
                    auto it = nidx.find(el->GetNode(k).get());
                    if (it != nidx.end())
                        xq += N(k) * coords[(size_t)it->second];
                }
                const auto sv = Mat33ToVoigt(sig);
                const double wq = std::max(w * detJ, 1e-18);
                if (barlow_hex8) {
                    x_sum += wq * xq;
                    for (int c = 0; c < 6; ++c)
                        sig_sum[(size_t)c] += wq * sv[(size_t)c];
                    w_sum += wq;
                } else {
                    samples.push_back({xq, sv, wq});
                }
            }
            if (barlow_hex8 && w_sum > 0.0) {
                const double inv_w = 1.0 / w_sum;
                for (int c = 0; c < 6; ++c)
                    sig_sum[(size_t)c] *= inv_w;
                samples.push_back({x_sum * inv_w, sig_sum, w_sum});
            }
            const int s1 = (int)samples.size();
            for (int nid : elem_all_nodes[ei])
                for (int si = s0; si < s1; ++si)
                    node_samples[(size_t)nid].push_back(si);
        }

        const auto nodal =
            ready ? SolveSprRecovery(coords, samples, node_samples, node_elems, elem_all_nodes, is_boundary)
                  : std::vector<std::array<double, 6>>((size_t)n_total, {0, 0, 0, 0, 0, 0});

        if (max_nodes > 0) {
            const int nw = std::min(n_total, max_nodes);
            for (int i = 0; i < nw; ++i) {
                if (out_voigt6) {
                    for (int c = 0; c < 6; ++c)
                        out_voigt6[6 * i + c] = nodal[(size_t)i][(size_t)c];
                }
                if (out_coords3) {
                    out_coords3[3 * i + 0] = coords[(size_t)i].x();
                    out_coords3[3 * i + 1] = coords[(size_t)i].y();
                    out_coords3[3 * i + 2] = coords[(size_t)i].z();
                }
            }
        }
        return n_total;
    });
}

int omp_mp_nodes_bc_mask(OmpSys* s, int solid, const int* nodes, int n, int mask_xyz) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("roller boundary condition requires a displacement field");
    const int mask = mask_xyz & 7;
    if (mask == 0 || n <= 0)
        return 0;
    if (!nodes)
        throw std::runtime_error("null nodes array in omp_mp_nodes_bc_mask");
    for (int i = 0; i < n; ++i) {
        const int ni = nodes[i];
        if (ni < 0 || ni >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node id in omp_mp_nodes_bc_mask");
        auto nd = ms.nodes[(size_t)ni];
        if (mask == 7) {
            ms.df->NodeData(nd).SetFixed(true);
            continue;
        }
        const ChVector3d x0 = ms.df->NodeData(nd).GetPos();
        for (int a = 0; a < 3; ++a) {
            if ((mask & (1 << a)) == 0)
                continue;
            auto c = chrono_types::make_shared<OmpMpLinearConstraint>();
            c->Initialize(a, {{nd, ms.df, 1.0, x0[a]}});
            s->sys.Add(c);
        }
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_tie_node_face(OmpSys* s,
                         int slave_solid,
                         int slave_node,
                         int master_solid,
                         const int* master_nodes,
                         const double* weights,
                         int nw) {
    OMP_TRY
    auto& ms_s = GetMp(s, slave_solid);
    auto& ms_m = GetMp(s, master_solid);
    if (!ms_s.df || !ms_m.df)
        throw std::runtime_error("node-to-face tie requires displacement fields on both solids");
    if (slave_node < 0 || slave_node >= (int)ms_s.nodes.size())
        throw std::runtime_error("invalid slave node id in omp_mp_tie_node_face");
    if (!master_nodes || nw <= 0)
        throw std::runtime_error("node-to-face tie requires at least one master node");
    std::vector<OmpMpTieNodeFace::Term> terms;
    terms.reserve((size_t)nw + 1);
    auto ns = ms_s.nodes[(size_t)slave_node];
    terms.push_back({ns, ms_s.df, 1.0, ms_s.df->NodeData(ns).GetPos()});
    const double eq_w = 1.0 / (double)nw;
    for (int k = 0; k < nw; ++k) {
        const int mi = master_nodes[k];
        if (mi < 0 || mi >= (int)ms_m.nodes.size())
            throw std::runtime_error("invalid master node id in omp_mp_tie_node_face");
        auto nm = ms_m.nodes[(size_t)mi];
        const double wk = weights ? weights[k] : eq_w;
        terms.push_back({nm, ms_m.df, -wk, ms_m.df->NodeData(nm).GetPos()});
    }
    auto tie = chrono_types::make_shared<OmpMpTieNodeFace>();
    tie->Initialize(terms);
    s->sys.Add(tie);
    return s->AddItem(ItemKind::NodeLink, 3, tie);
    OMP_CATCH(-1)
}

int omp_mp_nodes_temp_values(OmpSys* s, int solid, const int* nodes, const double* values, int n, int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.tf)
        throw std::runtime_error("spatial temperature BC requires a temperature field");
    if (n <= 0)
        return 0;
    if (!nodes || !values)
        throw std::runtime_error("null nodes/values array in omp_mp_nodes_temp_values");
    auto fun = s->Fn(fn, 1.0);
    auto tf = ms.tf;
    std::vector<std::pair<std::shared_ptr<ChNodeFEAfieldXYZ>, double>> list;
    list.reserve((size_t)n);
    const double f0 = fun->GetVal(0.0);
    for (int i = 0; i < n; ++i) {
        const int ni = nodes[i];
        if (ni < 0 || ni >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node id in omp_mp_nodes_temp_values");
        auto nd = ms.nodes[(size_t)ni];
        tf->NodeData(nd).SetFixed(true);
        tf->NodeData(nd).T() = values[i] * f0;
        list.push_back({nd, values[i]});
    }
    s->prestep.push_back([tf, list, fun](double t) {
        const double ft = fun->GetVal(t);
        for (const auto& nv : list)
            tf->NodeData(nv.first).T() = nv.second * ft;
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_part_init_vel(OmpSys* s, int part, const double v3[3]) {
    OMP_TRY
    if (!s || part < 0 || part >= (int)s->parts.size() || !v3)
        throw std::runtime_error("invalid argument in omp_part_init_vel");
    const ChVector3d v = V(v3);
    std::set<ChNodeFEAbase*> seen;
    int count = 0;
    for (auto& el : s->parts[part].elems) {
        for (unsigned int k = 0; k < el->GetNumNodes(); ++k) {
            auto nb = el->GetNode(k);
            if (!nb || !seen.insert(nb.get()).second)
                continue;
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
                nr->SetPosDt(v);
                ++count;
            } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
                nx->SetPosDt(v);
                ++count;
            }
        }
    }
    return count;
    OMP_CATCH(-1)
}

int omp_mp_init_vel(OmpSys* s, int solid, const double v3[3]) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("initial nodal velocity requires a displacement field");
    if (!v3)
        throw std::runtime_error("null velocity vector in omp_mp_init_vel");
    const ChVector3d v = V(v3);
    for (auto& nd : ms.nodes)
        ms.df->NodeData(nd).SetPosDt(v);
    return (int)ms.nodes.size();
    OMP_CATCH(-1)
}

int omp_part_centrifugal_load(OmpSys* s,
                              int part,
                              const double axis3[3],
                              const double origin3[3],
                              double omega,
                              int fn) {
    OMP_TRY
    if (!s || part < 0 || part >= (int)s->parts.size() || !axis3 || !origin3)
        throw std::runtime_error("invalid argument in omp_part_centrifugal_load");
    ChVector3d u = V(axis3);
    if (!(u.Length2() > 1e-24))
        throw std::runtime_error("centrifugal load requires a nonzero rotation axis");
    u.Normalize();
    const ChVector3d origin = V(origin3);
    const double omega2 = omega * omega;
    auto fun = s->Fn(fn, 1.0);

    // Map ChNodeFEAbase* -> global node index in s->nodes.
    std::unordered_map<ChNodeFEAbase*, int> gmap;
    gmap.reserve(s->nodes.size());
    for (int i = 0; i < (int)s->nodes.size(); ++i)
        gmap[s->nodes[(size_t)i].get()] = i;

    std::map<std::pair<int, int>, double> mass_map;
    auto add_m = [&](int gi, int gj, double val) {
        if (gi >= 0 && gj >= 0 && std::abs(val) > 0.0 && std::isfinite(val))
            mass_map[{gi, gj}] += val;
    };

    constexpr double kG = 0.57735026918962576451;
    auto& elems = s->parts[part].elems;
    for (auto& el : elems) {
        if (auto t4 = std::dynamic_pointer_cast<ChElementTetraCorot_4>(el)) {
            if (!t4->GetMaterial())
                continue;
            const double rho = t4->GetMaterial()->GetDensity();
            const double vol = std::abs(t4->ComputeVolume());
            int g[4];
            for (int k = 0; k < 4; ++k) {
                auto it = gmap.find(t4->GetNode(k).get());
                g[k] = (it != gmap.end()) ? it->second : -1;
            }
            const double m_base = rho * vol / 20.0;
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    add_m(g[a], g[b], (a == b ? 2.0 : 1.0) * m_base);
        } else if (auto t10 = std::dynamic_pointer_cast<ChElementTetraCorot_10>(el)) {
            if (!t10->GetMaterial())
                continue;
            const double rho = t10->GetMaterial()->GetDensity();
            const double vol = std::abs(t10->ComputeVolume());
            int g[10];
            for (int k = 0; k < 10; ++k) {
                auto it = gmap.find(t10->GetNode(k).get());
                g[k] = (it != gmap.end()) ? it->second : -1;
            }
            // Use 5-point degree-3 Keast rule for exact nodal integration of linear-edge Tet10.
            // Row-lump when any entry is negative so nodal loads remain strictly positive-mass consistent.
            ChElementTetraCorot_10::ShapeVector N;
            double m_cons[10][10] = {};
            for (int q = 0; q < 5; ++q) {
                t10->ShapeFunctions(N, kTet5Pts[q].z2, kTet5Pts[q].z3, kTet5Pts[q].z4);
                const double w = kTet5Pts[q].w * vol * rho;
                for (int a = 0; a < 10; ++a)
                    for (int b = 0; b < 10; ++b)
                        m_cons[a][b] += w * N(0, a) * N(0, b);
            }
            for (int a = 0; a < 10; ++a)
                for (int b = 0; b < 10; ++b)
                    add_m(g[a], g[b], m_cons[a][b]);
        } else if (auto h8 = std::dynamic_pointer_cast<ChElementHexaCorot_8>(el)) {
            if (!h8->GetMaterial())
                continue;
            const double rho = h8->GetMaterial()->GetDensity();
            int g[8];
            for (int k = 0; k < 8; ++k) {
                auto it = gmap.find(h8->GetNode(k).get());
                g[k] = (it != gmap.end()) ? it->second : -1;
            }
            ChElementHexaCorot_8::ShapeVector N;
            ChMatrixDynamic<> J(3, 3), J1(3, 8);
            for (double xi : {-kG, kG})
                for (double eta : {-kG, kG})
                    for (double zeta : {-kG, kG}) {
                        h8->ShapeFunctions(N, xi, eta, zeta);
                        h8->ComputeJacobian(J, J1, ChVector3d(xi, eta, zeta));
                        const double w = std::abs(J.determinant()) * rho;
                        for (int a = 0; a < 8; ++a)
                            for (int b = 0; b < 8; ++b)
                                add_m(g[a], g[b], w * N(0, a) * N(0, b));
                    }
        } else if (auto h20 = std::dynamic_pointer_cast<ChElementHexaCorot_20>(el)) {
            if (!h20->GetMaterial())
                continue;
            const double rho = h20->GetMaterial()->GetDensity();
            int g[20];
            for (int k = 0; k < 20; ++k) {
                auto it = gmap.find(h20->GetNode(k).get());
                g[k] = (it != gmap.end()) ? it->second : -1;
            }
            // 3x3x3 Gauss rule integrates quadratic N_i * N_j * detJ accurately (degree <= 5).
            static const double kG3[3] = {-0.77459666924148337704, 0.0, 0.77459666924148337704};
            static const double kW3[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
            ChElementHexaCorot_20::ShapeVector N;
            ChMatrixDynamic<> J(3, 3), J1(3, 20);
            for (int ix = 0; ix < 3; ++ix)
                for (int iy = 0; iy < 3; ++iy)
                    for (int iz = 0; iz < 3; ++iz) {
                        h20->ShapeFunctions(N, kG3[ix], kG3[iy], kG3[iz]);
                        h20->ComputeJacobian(J, J1, ChVector3d(kG3[ix], kG3[iy], kG3[iz]));
                        const double w = kW3[ix] * kW3[iy] * kW3[iz] * std::abs(J.determinant()) * rho;
                        for (int a = 0; a < 20; ++a)
                            for (int b = 0; b < 20; ++b)
                                add_m(g[a], g[b], w * N(0, a) * N(0, b));
                    }
        } else {
            // General fallback for ANCF solids, shells, and beams: extract translational mass block from element.
            const unsigned int n_el = el->GetNumNodes();
            const unsigned int ndof = el->GetNumCoordsPosLevel();
            if (n_el == 0 || ndof == 0)
                continue;
            ChMatrixDynamic<> Me(ndof, ndof);
            Me.setZero();
            try {
                el->ComputeKRMmatricesGlobal(Me, 0.0, 0.0, 1.0);
            } catch (...) {
                continue;
            }
            std::vector<int> off(n_el, 0), gi(n_el, -1);
            unsigned int cur = 0;
            for (unsigned int a = 0; a < n_el; ++a) {
                off[a] = (int)cur;
                auto nb = el->GetNode(a);
                auto it = gmap.find(nb.get());
                if (it != gmap.end())
                    gi[a] = it->second;
                cur += el->GetNodeNumCoordsPosLevel(a);
            }
            for (unsigned int a = 0; a < n_el; ++a) {
                if (gi[a] < 0)
                    continue;
                if (off[a] + 3 > (int)ndof)
                    continue;
                for (unsigned int b = 0; b < n_el; ++b) {
                    if (gi[b] < 0 || off[b] + 3 > (int)ndof)
                        continue;
                    const double mij = (Me(off[a], off[b]) + Me(off[a] + 1, off[b] + 1) + Me(off[a] + 2, off[b] + 2)) / 3.0;
                    add_m(gi[a], gi[b], mij);
                }
            }
        }
    }

    std::vector<MassEntry> entries;
    entries.reserve(mass_map.size());
    for (const auto& kv : mass_map) {
        entries.push_back({kv.first.first, kv.first.second, kv.second});
        s->loaded_nodes.insert(kv.first.first);
    }
    if (entries.empty())
        return 0;

    s->loads_fn.push_back([s, entries, fun, u, origin, omega2](double t) {
        const double sc = s->load_scale * fun->GetVal(t) * omega2;
        if (sc == 0.0)
            return;
        auto node_pos = [&](int gi) -> ChVector3d {
            auto& nb = s->nodes[(size_t)gi];
            switch (s->NodeKindOf(gi)) {
                case omp::NodeKind::XyzRot:
                    return static_cast<ChNodeFEAxyzrot*>(nb.get())->GetPos();
                case omp::NodeKind::Xyz:
                    return static_cast<ChNodeFEAxyz*>(nb.get())->GetPos();
                default:
                    return VNULL;
            }
        };
        for (const auto& e : entries) {
            const ChVector3d f = RadialPerp(node_pos(e.j), origin, u) * (sc * e.mij);
            auto& nb = s->nodes[(size_t)e.i];
            switch (s->NodeKindOf(e.i)) {
                case omp::NodeKind::XyzRot: {
                    auto* nr = static_cast<ChNodeFEAxyzrot*>(nb.get());
                    nr->SetForce(nr->GetForce() + f);
                    break;
                }
                case omp::NodeKind::Xyz: {
                    auto* nx = static_cast<ChNodeFEAxyz*>(nb.get());
                    nx->SetForce(nx->GetForce() + f);
                    break;
                }
                default:
                    break;
            }
        }
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_centrifugal_load(OmpSys* s,
                            int solid,
                            const double axis3[3],
                            const double origin3[3],
                            double omega,
                            int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("centrifugal load requires a displacement field");
    if (!axis3 || !origin3)
        throw std::runtime_error("null axis/origin in omp_mp_centrifugal_load");
    ChVector3d u = V(axis3);
    if (!(u.Length2() > 1e-24))
        throw std::runtime_error("centrifugal load requires a nonzero rotation axis");
    u.Normalize();
    const ChVector3d origin = V(origin3);
    const double rho = ExtractMpDensity(ms);
    if (!(rho > 0.0))
        throw std::runtime_error("centrifugal load requires positive material density");
    const double omega2 = omega * omega;
    auto fun = s->Fn(fn, 1.0);

    std::unordered_map<ChNodeFEAbase*, int> nidx;
    nidx.reserve(ms.nodes.size());
    for (int i = 0; i < (int)ms.nodes.size(); ++i)
        nidx[ms.nodes[(size_t)i].get()] = i;

    std::map<std::pair<int, int>, double> mass_map;
    for (auto& el : ms.elems) {
        const unsigned int nn = el->GetNumNodes();
        std::vector<int> loc(nn, -1);
        for (unsigned int k = 0; k < nn; ++k) {
            auto it = nidx.find(el->GetNode(k).get());
            if (it != nidx.end())
                loc[k] = it->second;
        }
        const int order = el->GetQuadratureOrder();
        const int nq = el->GetNumMaterialPoints();
        ChMatrix33<> J;
        ChVector3d eta;
        ChRowVectorDynamic<> N;
        for (int q = 0; q < nq; ++q) {
            double w = 0.0;
            el->GetMaterialPointWeight(order, q, w, eta);
            const double detJ = std::abs(el->ComputeJ(eta, J));
            el->ComputeN(eta, N);
            const double factor = w * detJ * rho;
            for (unsigned int a = 0; a < nn && (int)a < N.size(); ++a) {
                if (loc[a] < 0)
                    continue;
                for (unsigned int b = 0; b < nn && (int)b < N.size(); ++b) {
                    if (loc[b] < 0)
                        continue;
                    const double mij = factor * N(a) * N(b);
                    if (mij != 0.0 && std::isfinite(mij))
                        mass_map[{loc[a], loc[b]}] += mij;
                }
            }
        }
    }

    std::vector<MassEntry> entries;
    entries.reserve(mass_map.size());
    for (const auto& kv : mass_map) {
        entries.push_back({kv.first.first, kv.first.second, kv.second});
        ms.loaded.insert(kv.first.first);
    }
    if (entries.empty())
        return 0;

    auto df = ms.df;
    auto nodes = ms.nodes;
    s->loads_fn.push_back([s, df, nodes, entries, fun, u, origin, omega2](double t) {
        const double sc = s->load_scale * fun->GetVal(t) * omega2;
        if (sc == 0.0)
            return;
        for (const auto& e : entries) {
            const ChVector3d r_perp = RadialPerp(df->NodeData(nodes[(size_t)e.j]).GetPos(), origin, u);
            auto& d = df->NodeData(nodes[(size_t)e.i]);
            d.SetLoad(d.GetLoad() + r_perp * (sc * e.mij));
        }
    });
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

namespace {

// Grounded 3-axis linear nodal spring (Winkler elastic foundation) with exact analytical
// diagonal tangent stiffness Jacobian K = diag(kx, ky, kz) on any translational ChLoadable
// (ChNodeFEAxyz, ChNodeFEAxyzrot, or OmpMpNodeLoadable):
//   Q(x) = -diag(kx, ky, kz) * (x - x0)
//   K    = -dQ/dx = diag(kx, ky, kz),  R = 0,  M = 0
// Works identically in Static, Modal, Frequency Response, and Transient analyses.
class OmpLoadNodalSpring : public ChLoadCustom {
  public:
    OmpLoadNodalSpring(std::shared_ptr<ChLoadable> ld, const ChVector3d& x0, const ChVector3d& k)
        : ChLoadCustom(std::move(ld)), m_x0(x0), m_k(k) {
        m_n_pos = loadable->GetLoadableNumCoordsPosLevel();
        m_n_vel = loadable->GetLoadableNumCoordsVelLevel();
    }

    virtual OmpLoadNodalSpring* Clone() const override { return new OmpLoadNodalSpring(*this); }

    virtual bool IsStiff() override { return true; }

    ChVector3d ReadPos(ChState* state_x) const {
        if (state_x) {
            return ChVector3d((*state_x)(0), (*state_x)(1), (*state_x)(2));
        }
        ChState x(m_n_pos, nullptr);
        loadable->LoadableGetStateBlockPosLevel(0, x);
        return ChVector3d(x(0), x(1), x(2));
    }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* /*state_w*/) override {
        const ChVector3d u = ReadPos(state_x) - m_x0;
        load_Q.setZero();
        load_Q(0) = -m_k.x() * u.x();
        load_Q(1) = -m_k.y() * u.y();
        load_Q(2) = -m_k.z() * u.z();
    }

    virtual void ComputeJacobian(ChState* state_x, ChStateDelta* /*state_w*/) override {
        ComputeQ(state_x, nullptr);
        if (!m_jacobians)
            return;
        m_jacobians->K.setZero(m_n_vel, m_n_vel);
        m_jacobians->R.setZero(m_n_vel, m_n_vel);
        m_jacobians->M.setZero(m_n_vel, m_n_vel);
        m_jacobians->K(0, 0) = m_k.x();
        m_jacobians->K(1, 1) = m_k.y();
        m_jacobians->K(2, 2) = m_k.z();
    }

  private:
    ChVector3d m_x0;
    ChVector3d m_k;
    int m_n_pos = 3;
    int m_n_vel = 3;
};

// Oblique planar roller 1-DOF linear bilateral constraint on a standard FEA node:
//   C(x) = n_hat . (x - x0) = 0,   C_q = [n_hat_x, n_hat_y, n_hat_z, (0..)]
// Leaves the two in-plane displacement DOFs completely unconstrained.
class OmpFeaPlaneRoller : public ChLinkBase {
  public:
    OmpFeaPlaneRoller() : m_n(0, 0, 1), m_x0(VNULL), m_react(0.0) {}
    OmpFeaPlaneRoller(const OmpFeaPlaneRoller& other)
        : ChLinkBase(other),
          m_xyz(other.m_xyz),
          m_rot(other.m_rot),
          m_n(other.m_n),
          m_x0(other.m_x0),
          m_constraint(other.m_constraint),
          m_react(other.m_react) {}
    OmpFeaPlaneRoller* Clone() const override { return new OmpFeaPlaneRoller(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAbase> node, const ChVector3d& normal) {
        ChVector3d nh = normal;
        if (!(nh.Length2() > 1e-24))
            throw std::runtime_error("planar roller requires a nonzero normal vector");
        nh.Normalize();
        m_n = nh;
        ChVariables* vp = nullptr;
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(node)) {
            m_xyz = nx;
            m_x0 = nx->GetPos();
            vp = &nx->Variables();
        } else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(node)) {
            m_rot = nr;
            m_x0 = nr->GetPos();
            vp = &nr->Variables();
        } else {
            throw std::runtime_error("planar roller requires a translational FEA node");
        }
        std::vector<ChVariables*> vars = {vp};
        m_constraint.SetVariables(vars);
        LoadConstraintJacobians();
    }

    ChVector3d NodePos() const { return m_xyz ? m_xyz->GetPos() : m_rot->GetPos(); }

    unsigned int GetNumAffectedCoords() override { return m_rot ? 6u : 3u; }
    unsigned int GetNumConstraintsBilateral() override { return 1; }

    double ViolationScalar() const { return m_n.Dot(NodePos() - m_x0); }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 1> c;
        c(0) = ViolationScalar();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override { L(off_L) = m_react; }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override { m_react = L(off_L); }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        m_constraint.AddJacobianTransposedTimesScalarInto(R, L(off_L) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        double cres = ViolationScalar() * c;
        if (do_clamp)
            cres = std::min(std::max(cres, -recovery_clamp), recovery_clamp);
        Qc(off_L) += cres;
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        m_constraint.SetLagrangeMultiplier(L(off_L));
        m_constraint.SetRightHandSide(Qc(off_L));
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        L(off_L) = m_constraint.GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        descriptor.InsertConstraint(&m_constraint);
    }
    void ConstraintsBiReset() override { m_constraint.SetRightHandSide(0.0); }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        double res = ViolationScalar() * factor;
        if (do_clamp)
            res = std::min(std::max(res, -recovery_clamp), recovery_clamp);
        m_constraint.SetRightHandSide(m_constraint.GetRightHandSide() + res);
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        m_constraint.Get_Cq_N(0).setZero();
        m_constraint.Get_Cq_N(0)(0) = m_n.x();
        m_constraint.Get_Cq_N(0)(1) = m_n.y();
        m_constraint.Get_Cq_N(0)(2) = m_n.z();
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        m_react = m_constraint.GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override { return {m_n * m_react, VNULL}; }
    ChWrenchd GetReaction2() const override { return {-m_n * m_react, VNULL}; }

    std::shared_ptr<ChNodeFEAxyz> m_xyz;
    std::shared_ptr<ChNodeFEAxyzrot> m_rot;
    ChVector3d m_n;
    ChVector3d m_x0;
    ChConstraintNgeneric m_constraint;
    double m_react;
};

// Oblique planar roller 1-DOF linear bilateral constraint on a multiphysics displacement node:
//   C(x) = n_hat . (x - x0) = 0,   C_q = [n_hat_x, n_hat_y, n_hat_z]
class OmpMpPlaneRoller : public ChLinkBase {
  public:
    OmpMpPlaneRoller() : m_n(0, 0, 1), m_x0(VNULL), m_react(0.0) {}
    OmpMpPlaneRoller(const OmpMpPlaneRoller& other)
        : ChLinkBase(other),
          m_node(other.m_node),
          m_df(other.m_df),
          m_n(other.m_n),
          m_x0(other.m_x0),
          m_constraint(other.m_constraint),
          m_react(other.m_react) {}
    OmpMpPlaneRoller* Clone() const override { return new OmpMpPlaneRoller(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAfieldXYZ> node,
                    std::shared_ptr<ChFieldDisplacement3D> df,
                    const ChVector3d& normal) {
        if (!node || !df)
            throw std::runtime_error("multiphysics planar roller requires a displacement node");
        ChVector3d nh = normal;
        if (!(nh.Length2() > 1e-24))
            throw std::runtime_error("planar roller requires a nonzero normal vector");
        nh.Normalize();
        m_node = std::move(node);
        m_df = std::move(df);
        m_n = nh;
        m_x0 = m_df->NodeData(m_node).GetPos();
        std::vector<ChVariables*> vars = {&m_df->NodeData(m_node).GetVariable()};
        m_constraint.SetVariables(vars);
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 3u; }
    unsigned int GetNumConstraintsBilateral() override { return 1; }

    double ViolationScalar() const { return m_n.Dot(m_df->NodeData(m_node).GetPos() - m_x0); }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 1> c;
        c(0) = ViolationScalar();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override { L(off_L) = m_react; }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override { m_react = L(off_L); }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        m_constraint.AddJacobianTransposedTimesScalarInto(R, L(off_L) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        double cres = ViolationScalar() * c;
        if (do_clamp)
            cres = std::min(std::max(cres, -recovery_clamp), recovery_clamp);
        Qc(off_L) += cres;
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        m_constraint.SetLagrangeMultiplier(L(off_L));
        m_constraint.SetRightHandSide(Qc(off_L));
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        L(off_L) = m_constraint.GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        descriptor.InsertConstraint(&m_constraint);
    }
    void ConstraintsBiReset() override { m_constraint.SetRightHandSide(0.0); }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        double res = ViolationScalar() * factor;
        if (do_clamp)
            res = std::min(std::max(res, -recovery_clamp), recovery_clamp);
        m_constraint.SetRightHandSide(m_constraint.GetRightHandSide() + res);
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        m_constraint.Get_Cq_N(0).setZero();
        m_constraint.Get_Cq_N(0)(0) = m_n.x();
        m_constraint.Get_Cq_N(0)(1) = m_n.y();
        m_constraint.Get_Cq_N(0)(2) = m_n.z();
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        m_react = m_constraint.GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override { return {m_n * m_react, VNULL}; }
    ChWrenchd GetReaction2() const override { return {-m_n * m_react, VNULL}; }

    std::shared_ptr<ChNodeFEAfieldXYZ> m_node;
    std::shared_ptr<ChFieldDisplacement3D> m_df;
    ChVector3d m_n;
    ChVector3d m_x0;
    ChConstraintNgeneric m_constraint;
    double m_react;
};

// 3-DOF linear cyclic symmetry constraint between a master node and a distinct slave node:
//   C(x_m, x_s) = (x_s - x0_s) - R * (x_m - x0_m) = 0,   C_q = [-R, +I]
// Exact constant Jacobian works identically in Static, Modal, Frequency, and Transient solves.
class OmpFeaCyclicTie : public ChLinkBase {
  public:
    OmpFeaCyclicTie() : m_xm0(VNULL), m_xs0(VNULL), m_react(VNULL) { m_R.setIdentity(); }
    OmpFeaCyclicTie(const OmpFeaCyclicTie& other)
        : ChLinkBase(other),
          m_m_xyz(other.m_m_xyz),
          m_m_rot(other.m_m_rot),
          m_s_xyz(other.m_s_xyz),
          m_s_rot(other.m_s_rot),
          m_xm0(other.m_xm0),
          m_xs0(other.m_xs0),
          m_R(other.m_R),
          m_react(other.m_react) {
        for (int a = 0; a < 3; ++a)
            m_c[a] = other.m_c[a];
    }
    OmpFeaCyclicTie* Clone() const override { return new OmpFeaCyclicTie(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAbase> master,
                    std::shared_ptr<ChNodeFEAbase> slave,
                    const double rot9[9]) {
        if (!master || !slave || master.get() == slave.get())
            throw std::runtime_error("cyclic tie requires two distinct translational FEA nodes");
        ChVariables* vm = nullptr;
        ChVariables* vs = nullptr;
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(master)) {
            m_m_xyz = nx;
            m_xm0 = nx->GetPos();
            vm = &nx->Variables();
        } else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(master)) {
            m_m_rot = nr;
            m_xm0 = nr->GetPos();
            vm = &nr->Variables();
        } else {
            throw std::runtime_error("cyclic tie master node has no translational DOFs");
        }
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(slave)) {
            m_s_xyz = nx;
            m_xs0 = nx->GetPos();
            vs = &nx->Variables();
        } else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(slave)) {
            m_s_rot = nr;
            m_xs0 = nr->GetPos();
            vs = &nr->Variables();
        } else {
            throw std::runtime_error("cyclic tie slave node has no translational DOFs");
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                m_R(r, c) = rot9[3 * r + c];
        for (int a = 0; a < 3; ++a)
            m_c[a].SetVariables(vm, vs);
        LoadConstraintJacobians();
    }

    ChVector3d MasterPos() const { return m_m_xyz ? m_m_xyz->GetPos() : m_m_rot->GetPos(); }
    ChVector3d SlavePos() const { return m_s_xyz ? m_s_xyz->GetPos() : m_s_rot->GetPos(); }

    unsigned int GetNumAffectedCoords() override { return (m_m_rot ? 6u : 3u) + (m_s_rot ? 6u : 3u); }
    unsigned int GetNumConstraintsBilateral() override { return 3; }

    ChVector3d ViolationVec() const {
        const Eigen::Vector3d um = (MasterPos() - m_xm0).eigen();
        const Eigen::Vector3d us = (SlavePos() - m_xs0).eigen();
        const Eigen::Vector3d r = us - m_R * um;
        return ChVector3d(r(0), r(1), r(2));
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 3> c;
        const ChVector3d r = ViolationVec();
        c << r.x(), r.y(), r.z();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        L.segment(off_L, 3) = m_react.eigen();
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        m_react = L.segment(off_L, 3);
    }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            m_c[a].AddJacobianTransposedTimesScalarInto(R, L(off_L + a) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * c;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            Qc(off_L + a) += r[a];
        }
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a) {
            m_c[a].SetLagrangeMultiplier(L(off_L + a));
            m_c[a].SetRightHandSide(Qc(off_L + a));
        }
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            L(off_L + a) = m_c[a].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            descriptor.InsertConstraint(&m_c[a]);
    }
    void ConstraintsBiReset() override {
        for (int a = 0; a < 3; ++a)
            m_c[a].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * factor;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            m_c[a].SetRightHandSide(m_c[a].GetRightHandSide() + r[a]);
        }
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        for (int a = 0; a < 3; ++a) {
            m_c[a].Get_Cq_a().setZero();
            m_c[a].Get_Cq_a()(0) = -m_R(a, 0);
            m_c[a].Get_Cq_a()(1) = -m_R(a, 1);
            m_c[a].Get_Cq_a()(2) = -m_R(a, 2);
            m_c[a].Get_Cq_b().setZero();
            m_c[a].Get_Cq_b()(a) = 1.0;
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        for (int a = 0; a < 3; ++a)
            m_react[a] = m_c[a].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override { return {m_react, VNULL}; }
    ChWrenchd GetReaction2() const override {
        const Eigen::Vector3d fm = -(m_R.transpose() * m_react.eigen());
        return {ChVector3d(fm(0), fm(1), fm(2)), VNULL};
    }

    std::shared_ptr<ChNodeFEAxyz> m_m_xyz, m_s_xyz;
    std::shared_ptr<ChNodeFEAxyzrot> m_m_rot, m_s_rot;
    ChVector3d m_xm0, m_xs0;
    Eigen::Matrix3d m_R;
    ChConstraintTwoGeneric m_c[3];
    ChVector3d m_react;
};

// 3-DOF linear cyclic symmetry constraint on multiphysics displacement nodes:
//   C(x_m, x_s) = (x_s - x0_s) - R * (x_m - x0_m) = 0,   C_q = [-R, +I]
class OmpMpCyclicTie : public ChLinkBase {
  public:
    OmpMpCyclicTie() : m_xm0(VNULL), m_xs0(VNULL), m_react(VNULL) { m_R.setIdentity(); }
    OmpMpCyclicTie(const OmpMpCyclicTie& other)
        : ChLinkBase(other),
          m_nm(other.m_nm),
          m_ns(other.m_ns),
          m_dfm(other.m_dfm),
          m_dfs(other.m_dfs),
          m_xm0(other.m_xm0),
          m_xs0(other.m_xs0),
          m_R(other.m_R),
          m_react(other.m_react) {
        for (int a = 0; a < 3; ++a)
            m_c[a] = other.m_c[a];
    }
    OmpMpCyclicTie* Clone() const override { return new OmpMpCyclicTie(*this); }

    void Initialize(std::shared_ptr<ChNodeFEAfieldXYZ> nm,
                    std::shared_ptr<ChFieldDisplacement3D> dfm,
                    std::shared_ptr<ChNodeFEAfieldXYZ> ns,
                    std::shared_ptr<ChFieldDisplacement3D> dfs,
                    const double rot9[9]) {
        if (!nm || !ns || !dfm || !dfs)
            throw std::runtime_error("multiphysics cyclic tie requires displacement fields on both solids");
        if (nm.get() == ns.get() && dfm.get() == dfs.get())
            throw std::runtime_error("cyclic tie requires two distinct nodes");
        m_nm = std::move(nm);
        m_dfm = std::move(dfm);
        m_ns = std::move(ns);
        m_dfs = std::move(dfs);
        m_xm0 = m_dfm->NodeData(m_nm).GetPos();
        m_xs0 = m_dfs->NodeData(m_ns).GetPos();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                m_R(r, c) = rot9[3 * r + c];
        ChVariables* vm = &m_dfm->NodeData(m_nm).GetVariable();
        ChVariables* vs = &m_dfs->NodeData(m_ns).GetVariable();
        for (int a = 0; a < 3; ++a)
            m_c[a].SetVariables(vm, vs);
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 6u; }
    unsigned int GetNumConstraintsBilateral() override { return 3; }

    ChVector3d ViolationVec() const {
        const Eigen::Vector3d um = (m_dfm->NodeData(m_nm).GetPos() - m_xm0).eigen();
        const Eigen::Vector3d us = (m_dfs->NodeData(m_ns).GetPos() - m_xs0).eigen();
        const Eigen::Vector3d r = us - m_R * um;
        return ChVector3d(r(0), r(1), r(2));
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 3> c;
        const ChVector3d r = ViolationVec();
        c << r.x(), r.y(), r.z();
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        L.segment(off_L, 3) = m_react.eigen();
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        m_react = L.segment(off_L, 3);
    }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            m_c[a].AddJacobianTransposedTimesScalarInto(R, L(off_L + a) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * c;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            Qc(off_L + a) += r[a];
        }
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a) {
            m_c[a].SetLagrangeMultiplier(L(off_L + a));
            m_c[a].SetRightHandSide(Qc(off_L + a));
        }
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            L(off_L + a) = m_c[a].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (int a = 0; a < 3; ++a)
            descriptor.InsertConstraint(&m_c[a]);
    }
    void ConstraintsBiReset() override {
        for (int a = 0; a < 3; ++a)
            m_c[a].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        ChVector3d r = ViolationVec() * factor;
        for (int a = 0; a < 3; ++a) {
            if (do_clamp)
                r[a] = std::min(std::max(r[a], -recovery_clamp), recovery_clamp);
            m_c[a].SetRightHandSide(m_c[a].GetRightHandSide() + r[a]);
        }
    }
    void ConstraintsBiLoad_Ct(double) override {}
    void LoadConstraintJacobians() override {
        for (int a = 0; a < 3; ++a) {
            m_c[a].Get_Cq_a().setZero();
            m_c[a].Get_Cq_a()(0) = -m_R(a, 0);
            m_c[a].Get_Cq_a()(1) = -m_R(a, 1);
            m_c[a].Get_Cq_a()(2) = -m_R(a, 2);
            m_c[a].Get_Cq_b().setZero();
            m_c[a].Get_Cq_b()(a) = 1.0;
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        for (int a = 0; a < 3; ++a)
            m_react[a] = m_c[a].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override { return {m_react, VNULL}; }
    ChWrenchd GetReaction2() const override {
        const Eigen::Vector3d fm = -(m_R.transpose() * m_react.eigen());
        return {ChVector3d(fm(0), fm(1), fm(2)), VNULL};
    }

    std::shared_ptr<ChNodeFEAfieldXYZ> m_nm, m_ns;
    std::shared_ptr<ChFieldDisplacement3D> m_dfm, m_dfs;
    ChVector3d m_xm0, m_xs0;
    Eigen::Matrix3d m_R;
    ChConstraintTwoGeneric m_c[3];
    ChVector3d m_react;
};

// Rheonomic per-axis prescribed displacement over a set of multiphysics displacement nodes:
//   C_{i,a}(x, t) = (x_i[a] - x0_i[a]) - load_scale * fn_a(t) = 0,   dC/dt = -load_scale * fn_a'(t)
// Leaves unchecked axes completely free (Poisson / incompressible lateral contraction).
class OmpMpDispMaskLink : public ChLinkBase {
  public:
    struct Row {
        std::shared_ptr<ChNodeFEAfieldXYZ> node;
        int axis = 0;
        double x0 = 0.0;
    };

    OmpMpDispMaskLink() = default;
    OmpMpDispMaskLink(const OmpMpDispMaskLink& other)
        : ChLinkBase(other),
          m_sys(other.m_sys),
          m_df(other.m_df),
          m_rows(other.m_rows),
          m_constraints(other.m_constraints),
          m_react(other.m_react) {
        for (int a = 0; a < 3; ++a)
            m_fn[a] = other.m_fn[a];
    }
    OmpMpDispMaskLink* Clone() const override { return new OmpMpDispMaskLink(*this); }

    void Initialize(const OmpSys* sys_ptr,
                    std::shared_ptr<ChFieldDisplacement3D> df,
                    const std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes,
                    int mask_xyz,
                    std::shared_ptr<ChFunction> fns[3]) {
        m_sys = sys_ptr;
        m_df = std::move(df);
        for (int a = 0; a < 3; ++a)
            m_fn[a] = fns[a];
        m_rows.clear();
        std::set<std::pair<ChNodeFEAfieldXYZ*, int>> seen;
        for (const auto& nd : nodes) {
            if (!nd)
                continue;
            const ChVector3d x0 = m_df->NodeData(nd).GetPos();
            for (int a = 0; a < 3; ++a) {
                if ((mask_xyz & (1 << a)) == 0)
                    continue;
                if (!seen.insert({nd.get(), a}).second)
                    continue;
                m_rows.push_back({nd, a, x0[a]});
            }
        }
        m_constraints.resize(m_rows.size());
        m_react.assign(m_rows.size(), 0.0);
        for (size_t k = 0; k < m_rows.size(); ++k) {
            std::vector<ChVariables*> vars = {&m_df->NodeData(m_rows[k].node).GetVariable()};
            m_constraints[k].SetVariables(vars);
        }
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 3u * (unsigned int)m_rows.size(); }
    unsigned int GetNumConstraintsBilateral() override { return (unsigned int)m_rows.size(); }

    double EvalTime() const { return m_sys ? m_sys->sys.GetChTime() : GetChTime(); }
    double LoadScale() const { return m_sys ? m_sys->load_scale : 1.0; }

    double ViolationAt(size_t k) const {
        const auto& row = m_rows[k];
        const double p = m_df->NodeData(row.node).GetPos()[row.axis];
        const double target = m_fn[row.axis] ? LoadScale() * m_fn[row.axis]->GetVal(EvalTime()) : 0.0;
        return (p - row.x0) - target;
    }

    double CtAt(size_t k) const {
        const int a = m_rows[k].axis;
        return m_fn[a] ? (-LoadScale() * m_fn[a]->GetDer(EvalTime())) : 0.0;
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorDynamic<> c((Eigen::Index)m_rows.size());
        for (size_t k = 0; k < m_rows.size(); ++k)
            c((Eigen::Index)k) = ViolationAt(k);
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            L(off_L + (unsigned int)k) = m_react[k];
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_react[k] = L(off_L + (unsigned int)k);
    }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].AddJacobianTransposedTimesScalarInto(R, L(off_L + (unsigned int)k) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            double cres = ViolationAt(k) * c;
            if (do_clamp)
                cres = std::min(std::max(cres, -recovery_clamp), recovery_clamp);
            Qc(off_L + (unsigned int)k) += cres;
        }
    }
    void IntLoadConstraint_Ct(const unsigned int off_L,
                              ChVectorDynamic<>& Qc,
                              const double c,
                              const double) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            Qc(off_L + (unsigned int)k) += CtAt(k) * c;
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            m_constraints[k].SetLagrangeMultiplier(L(off_L + (unsigned int)k));
            m_constraints[k].SetRightHandSide(Qc(off_L + (unsigned int)k));
        }
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            L(off_L + (unsigned int)k) = m_constraints[k].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            descriptor.InsertConstraint(&m_constraints[k]);
    }
    void ConstraintsBiReset() override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            double res = ViolationAt(k) * factor;
            if (do_clamp)
                res = std::min(std::max(res, -recovery_clamp), recovery_clamp);
            m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + res);
        }
    }
    void ConstraintsBiLoad_Ct(double factor = 1.0) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + CtAt(k) * factor);
    }
    void LoadConstraintJacobians() override {
        for (size_t k = 0; k < m_rows.size(); ++k) {
            m_constraints[k].Get_Cq_N(0).setZero();
            m_constraints[k].Get_Cq_N(0)(m_rows[k].axis) = 1.0;
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_react[k] = m_constraints[k].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override {
        ChVector3d f(0, 0, 0);
        for (size_t k = 0; k < m_rows.size(); ++k)
            f[m_rows[k].axis] += m_react[k];
        return {f, VNULL};
    }
    ChWrenchd GetReaction2() const override {
        ChVector3d f(0, 0, 0);
        for (size_t k = 0; k < m_rows.size(); ++k)
            f[m_rows[k].axis] -= m_react[k];
        return {f, VNULL};
    }

    const OmpSys* m_sys = nullptr;
    std::shared_ptr<ChFieldDisplacement3D> m_df;
    std::shared_ptr<ChFunction> m_fn[3];
    std::vector<Row> m_rows;
    std::vector<ChConstraintNgeneric> m_constraints;
    std::vector<double> m_react;
};

// Rheonomic per-axis prescribed displacement over a set of standard FEA nodes (ChNodeFEAxyz / ChNodeFEAxyzrot).
class OmpFeaDispMaskLink : public ChLinkBase {
  public:
    struct Row {
        std::shared_ptr<ChNodeFEAxyz> xyz;
        std::shared_ptr<ChNodeFEAxyzrot> rot;
        int axis = 0;
        double x0 = 0.0;
    };

    OmpFeaDispMaskLink() = default;
    OmpFeaDispMaskLink(const OmpFeaDispMaskLink& other)
        : ChLinkBase(other),
          m_sys(other.m_sys),
          m_rows(other.m_rows),
          m_constraints(other.m_constraints),
          m_react(other.m_react) {
        for (int a = 0; a < 3; ++a)
            m_fn[a] = other.m_fn[a];
    }
    OmpFeaDispMaskLink* Clone() const override { return new OmpFeaDispMaskLink(*this); }

    void Initialize(const OmpSys* sys_ptr,
                    const std::vector<std::shared_ptr<ChNodeFEAbase>>& nodes,
                    int mask_xyz,
                    std::shared_ptr<ChFunction> fns[3]) {
        m_sys = sys_ptr;
        for (int a = 0; a < 3; ++a)
            m_fn[a] = fns[a];
        m_rows.clear();
        std::vector<ChVariables*> row_vars;
        std::set<std::pair<ChNodeFEAbase*, int>> seen;
        for (const auto& nb : nodes) {
            if (!nb)
                continue;
            auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb);
            auto nr = nx ? nullptr : std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb);
            if (!nx && !nr)
                throw std::runtime_error("per-DOF prescribed motion requires translational FEA nodes");
            const ChVector3d x0 = nx ? nx->GetPos() : nr->GetPos();
            ChVariables* vp = nx ? static_cast<ChVariables*>(&nx->Variables())
                                 : static_cast<ChVariables*>(&nr->Variables());
            for (int a = 0; a < 3; ++a) {
                if ((mask_xyz & (1 << a)) == 0)
                    continue;
                if (!seen.insert({nb.get(), a}).second)
                    continue;
                m_rows.push_back({nx, nr, a, x0[a]});
                row_vars.push_back(vp);
            }
        }
        m_constraints.resize(m_rows.size());
        m_react.assign(m_rows.size(), 0.0);
        for (size_t k = 0; k < m_rows.size(); ++k) {
            std::vector<ChVariables*> vars = {row_vars[k]};
            m_constraints[k].SetVariables(vars);
        }
        LoadConstraintJacobians();
    }

    unsigned int GetNumAffectedCoords() override { return 3u * (unsigned int)m_rows.size(); }
    unsigned int GetNumConstraintsBilateral() override { return (unsigned int)m_rows.size(); }

    double EvalTime() const { return m_sys ? m_sys->sys.GetChTime() : GetChTime(); }
    double LoadScale() const { return m_sys ? m_sys->load_scale : 1.0; }

    double ViolationAt(size_t k) const {
        const auto& row = m_rows[k];
        const ChVector3d pos = row.xyz ? row.xyz->GetPos() : row.rot->GetPos();
        const double target = m_fn[row.axis] ? LoadScale() * m_fn[row.axis]->GetVal(EvalTime()) : 0.0;
        return (pos[row.axis] - row.x0) - target;
    }

    double CtAt(size_t k) const {
        const int a = m_rows[k].axis;
        return m_fn[a] ? (-LoadScale() * m_fn[a]->GetDer(EvalTime())) : 0.0;
    }

    ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorDynamic<> c((Eigen::Index)m_rows.size());
        for (size_t k = 0; k < m_rows.size(); ++k)
            c((Eigen::Index)k) = ViolationAt(k);
        return c;
    }

    void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }
    void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            L(off_L + (unsigned int)k) = m_react[k];
    }
    void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_react[k] = L(off_L + (unsigned int)k);
    }
    void IntLoadResidual_CqL(const unsigned int off_L,
                             ChVectorDynamic<>& R,
                             const ChVectorDynamic<>& L,
                             const double c) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].AddJacobianTransposedTimesScalarInto(R, L(off_L + (unsigned int)k) * c);
    }
    void IntLoadConstraint_C(const unsigned int off_L,
                             ChVectorDynamic<>& Qc,
                             const double c,
                             const double,
                             bool do_clamp,
                             double recovery_clamp) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            double cres = ViolationAt(k) * c;
            if (do_clamp)
                cres = std::min(std::max(cres, -recovery_clamp), recovery_clamp);
            Qc(off_L + (unsigned int)k) += cres;
        }
    }
    void IntLoadConstraint_Ct(const unsigned int off_L,
                              ChVectorDynamic<>& Qc,
                              const double c,
                              const double) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            Qc(off_L + (unsigned int)k) += CtAt(k) * c;
    }
    void IntToDescriptor(const unsigned int,
                         const ChStateDelta&,
                         const ChVectorDynamic<>&,
                         const unsigned int off_L,
                         const ChVectorDynamic<>& L,
                         const ChVectorDynamic<>& Qc) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            m_constraints[k].SetLagrangeMultiplier(L(off_L + (unsigned int)k));
            m_constraints[k].SetRightHandSide(Qc(off_L + (unsigned int)k));
        }
    }
    void IntFromDescriptor(const unsigned int,
                           ChStateDelta&,
                           const unsigned int off_L,
                           ChVectorDynamic<>& L) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            L(off_L + (unsigned int)k) = m_constraints[k].GetLagrangeMultiplier();
    }
    void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            descriptor.InsertConstraint(&m_constraints[k]);
    }
    void ConstraintsBiReset() override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].SetRightHandSide(0.0);
    }
    void ConstraintsBiLoad_C(double factor = 1.0, double recovery_clamp = 0.1, bool do_clamp = false) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k) {
            double res = ViolationAt(k) * factor;
            if (do_clamp)
                res = std::min(std::max(res, -recovery_clamp), recovery_clamp);
            m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + res);
        }
    }
    void ConstraintsBiLoad_Ct(double factor = 1.0) override {
        if (!IsActive())
            return;
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + CtAt(k) * factor);
    }
    void LoadConstraintJacobians() override {
        for (size_t k = 0; k < m_rows.size(); ++k) {
            m_constraints[k].Get_Cq_N(0).setZero();
            m_constraints[k].Get_Cq_N(0)(m_rows[k].axis) = 1.0;
        }
    }
    void ConstraintsFetch_react(double factor = 1.0) override {
        for (size_t k = 0; k < m_rows.size(); ++k)
            m_react[k] = m_constraints[k].GetLagrangeMultiplier() * factor;
    }

  private:
    ChFramed GetFrame1Abs() const override { return ChFramed(); }
    ChFramed GetFrame2Abs() const override { return ChFramed(); }
    ChWrenchd GetReaction1() const override {
        ChVector3d f(0, 0, 0);
        for (size_t k = 0; k < m_rows.size(); ++k)
            f[m_rows[k].axis] += m_react[k];
        return {f, VNULL};
    }
    ChWrenchd GetReaction2() const override {
        ChVector3d f(0, 0, 0);
        for (size_t k = 0; k < m_rows.size(); ++k)
            f[m_rows[k].axis] -= m_react[k];
        return {f, VNULL};
    }

    const OmpSys* m_sys = nullptr;
    std::shared_ptr<ChFunction> m_fn[3];
    std::vector<Row> m_rows;
    std::vector<ChConstraintNgeneric> m_constraints;
    std::vector<double> m_react;
};

}  // namespace

extern "C" {

int omp_fea_init_vel(OmpSys* s, int part, const double v3[3]) {
    return omp_part_init_vel(s, part, v3);
}

int omp_fea_nodal_force_add(OmpSys* s, const int* nodes, const double* forces3, int n, int fn) {
    OMP_TRY
    if (!s || n < 0)
        throw std::runtime_error("invalid argument in omp_fea_nodal_force_add");
    if (n == 0)
        return 0;
    if (!nodes || !forces3)
        throw std::runtime_error("null array in omp_fea_nodal_force_add");
    auto fun = s->Fn(fn, 1.0);
    std::vector<std::pair<int, ChVector3d>> entries;
    entries.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int nid = nodes[i];
        if (nid < 0 || nid >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in omp_fea_nodal_force_add");
        auto nb = s->nodes[(size_t)nid];
        if (!std::dynamic_pointer_cast<ChNodeFEAxyz>(nb) && !std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
            throw std::runtime_error("nodal forces require nodes with position degrees of freedom");
        const ChVector3d F(forces3[3 * i], forces3[3 * i + 1], forces3[3 * i + 2]);
        if (F.Length2() == 0.0)
            continue;
        entries.push_back({nid, F});
        s->loaded_nodes.insert(nid);
    }
    if (entries.empty())
        return 0;
    s->loads_fn.push_back([s, entries, fun](double t) {
        const double sc = s->load_scale * fun->GetVal(t);
        if (sc == 0.0)
            return;
        for (const auto& e : entries) {
            auto& nb = s->nodes[(size_t)e.first];
            switch (s->NodeKindOf(e.first)) {
                case omp::NodeKind::XyzRot: {
                    auto* nr = static_cast<ChNodeFEAxyzrot*>(nb.get());
                    nr->SetForce(nr->GetForce() + e.second * sc);
                    break;
                }
                case omp::NodeKind::Xyz: {
                    auto* nx = static_cast<ChNodeFEAxyz*>(nb.get());
                    nx->SetForce(nx->GetForce() + e.second * sc);
                    break;
                }
                default:
                    break;
            }
        }
    });
    return (int)s->loads_fn.size() - 1;
    OMP_CATCH(-1)
}

int omp_mp_nodal_force_add(OmpSys* s, int solid, const int* nodes, const double* forces3, int n, int fn) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("nodal forces require a multiphysics displacement field");
    if (n < 0)
        throw std::runtime_error("invalid count in omp_mp_nodal_force_add");
    if (n == 0)
        return 0;
    if (!nodes || !forces3)
        throw std::runtime_error("null array in omp_mp_nodal_force_add");
    auto fun = s->Fn(fn, 1.0);
    std::vector<std::pair<int, ChVector3d>> entries;
    entries.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int nid = nodes[i];
        if (nid < 0 || nid >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node id in omp_mp_nodal_force_add");
        const ChVector3d F(forces3[3 * i], forces3[3 * i + 1], forces3[3 * i + 2]);
        if (F.Length2() == 0.0)
            continue;
        entries.push_back({nid, F});
        ms.loaded.insert(nid);
    }
    if (entries.empty())
        return 0;
    auto df = ms.df;
    auto mp_nodes = ms.nodes;
    s->loads_fn.push_back([s, df, mp_nodes, entries, fun](double t) {
        const double sc = s->load_scale * fun->GetVal(t);
        if (sc == 0.0)
            return;
        for (const auto& e : entries) {
            auto& d = df->NodeData(mp_nodes[(size_t)e.first]);
            d.SetLoad(d.GetLoad() + e.second * sc);
        }
    });
    return (int)s->loads_fn.size() - 1;
    OMP_CATCH(-1)
}

int omp_fea_nodal_spring_add(OmpSys* s, int node_id, double kx, double ky, double kz) {
    OMP_TRY
    if (!s || node_id < 0 || node_id >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id in omp_fea_nodal_spring_add");
    if (kx < 0.0 || ky < 0.0 || kz < 0.0 || !std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz))
        throw std::runtime_error("nodal spring stiffness must be finite and non-negative");
    if (kx == 0.0 && ky == 0.0 && kz == 0.0)
        return 0;
    auto nb = s->nodes[(size_t)node_id];
    std::shared_ptr<ChLoadable> ld;
    ChVector3d x0(VNULL);
    if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        ld = nx;
        x0 = nx->GetPos();
    } else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        ld = nr;
        x0 = nr->GetPos();
    } else {
        throw std::runtime_error("nodal spring requires a translational FEA node");
    }
    auto load = chrono_types::make_shared<OmpLoadNodalSpring>(ld, x0, ChVector3d(kx, ky, kz));
    s->Loads()->Add(load);
    s->loaded_nodes.insert(node_id);
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_nodal_spring_add(OmpSys* s, int solid, int node_id, double kx, double ky, double kz) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("nodal spring requires a multiphysics displacement field");
    if (node_id < 0 || node_id >= (int)ms.nodes.size())
        throw std::runtime_error("invalid node id in omp_mp_nodal_spring_add");
    if (kx < 0.0 || ky < 0.0 || kz < 0.0 || !std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz))
        throw std::runtime_error("nodal spring stiffness must be finite and non-negative");
    if (kx == 0.0 && ky == 0.0 && kz == 0.0)
        return 0;
    auto nd = ms.nodes[(size_t)node_id];
    const ChVector3d x0 = ms.df->NodeData(nd).GetPos();
    auto ld = chrono_types::make_shared<OmpMpNodeLoadable>(ms.df, nd);
    auto load = chrono_types::make_shared<OmpLoadNodalSpring>(ld, x0, ChVector3d(kx, ky, kz));
    s->Loads()->Add(load);
    ms.loaded.insert(node_id);
    return 0;
    OMP_CATCH(-1)
}

int omp_fea_node_plane_roller_add(OmpSys* s, int node, const double normal[3]) {
    OMP_TRY
    if (!s || node < 0 || node >= (int)s->nodes.size() || !normal)
        throw std::runtime_error("invalid argument in omp_fea_node_plane_roller_add");
    auto l = chrono_types::make_shared<OmpFeaPlaneRoller>();
    l->Initialize(s->nodes[(size_t)node], V(normal));
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_mp_node_plane_roller_add(OmpSys* s, int solid, int node, const double normal[3]) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("planar roller requires a multiphysics displacement field");
    if (node < 0 || node >= (int)ms.nodes.size() || !normal)
        throw std::runtime_error("invalid argument in omp_mp_node_plane_roller_add");
    auto l = chrono_types::make_shared<OmpMpPlaneRoller>();
    l->Initialize(ms.nodes[(size_t)node], ms.df, V(normal));
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_fea_node_cyclic_tie_add(OmpSys* s, int master_node, int slave_node, const double rot9[9]) {
    OMP_TRY
    if (!s || !rot9 || master_node < 0 || master_node >= (int)s->nodes.size() ||
        slave_node < 0 || slave_node >= (int)s->nodes.size())
        throw std::runtime_error("invalid argument in omp_fea_node_cyclic_tie_add");
    auto l = chrono_types::make_shared<OmpFeaCyclicTie>();
    l->Initialize(s->nodes[(size_t)master_node], s->nodes[(size_t)slave_node], rot9);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_mp_node_cyclic_tie_add(OmpSys* s,
                               int master_solid,
                               int master_node,
                               int slave_solid,
                               int slave_node,
                               const double rot9[9]) {
    OMP_TRY
    auto& ms_m = GetMp(s, master_solid);
    auto& ms_s = GetMp(s, slave_solid);
    if (!ms_m.df || !ms_s.df)
        throw std::runtime_error("cyclic tie requires displacement fields on both solids");
    if (!rot9 || master_node < 0 || master_node >= (int)ms_m.nodes.size() ||
        slave_node < 0 || slave_node >= (int)ms_s.nodes.size())
        throw std::runtime_error("invalid argument in omp_mp_node_cyclic_tie_add");
    auto l = chrono_types::make_shared<OmpMpCyclicTie>();
    l->Initialize(ms_m.nodes[(size_t)master_node], ms_m.df, ms_s.nodes[(size_t)slave_node], ms_s.df, rot9);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_mp_nodes_disp_mask(OmpSys* s,
                           int solid,
                           const int* nodes,
                           int n,
                           int mask_xyz,
                           int fn_x,
                           int fn_y,
                           int fn_z) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!ms.df)
        throw std::runtime_error("prescribed displacement requires a multiphysics displacement field");
    const int mask = mask_xyz & 7;
    if (mask == 0 || n <= 0)
        throw std::runtime_error("prescribed displacement requires at least one node and one constrained axis");
    if (!nodes)
        throw std::runtime_error("null nodes array in omp_mp_nodes_disp_mask");
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> list;
    list.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int ni = nodes[i];
        if (ni < 0 || ni >= (int)ms.nodes.size())
            throw std::runtime_error("invalid node id in omp_mp_nodes_disp_mask");
        list.push_back(ms.nodes[(size_t)ni]);
    }
    std::shared_ptr<ChFunction> fns[3] = {s->Fn(fn_x, 0.0), s->Fn(fn_y, 0.0), s->Fn(fn_z, 0.0)};
    auto l = chrono_types::make_shared<OmpMpDispMaskLink>();
    l->Initialize(s, ms.df, list, mask, fns);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_fea_nodes_disp_mask(OmpSys* s,
                            const int* nodes,
                            int n,
                            int mask_xyz,
                            int fn_x,
                            int fn_y,
                            int fn_z) {
    OMP_TRY
    if (!s || !nodes || n <= 0)
        throw std::runtime_error("invalid argument in omp_fea_nodes_disp_mask");
    const int mask = mask_xyz & 7;
    if (mask == 0)
        throw std::runtime_error("prescribed displacement requires at least one constrained axis");
    std::vector<std::shared_ptr<ChNodeFEAbase>> list;
    list.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const int ni = nodes[i];
        if (ni < 0 || ni >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in omp_fea_nodes_disp_mask");
        list.push_back(s->nodes[(size_t)ni]);
    }
    std::shared_ptr<ChFunction> fns[3] = {s->Fn(fn_x, 0.0), s->Fn(fn_y, 0.0), s->Fn(fn_z, 0.0)};
    auto l = chrono_types::make_shared<OmpFeaDispMaskLink>();
    l->Initialize(s, list, mask, fns);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_mp_creep_add(OmpSys* s,
                     int solid,
                     double rho,
                     double young,
                     double poisson,
                     double A,
                     double N,
                     double M,
                     int law) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!(rho > 0.0) || !std::isfinite(rho))
        throw std::runtime_error("creep material requires positive density");
    if (!(young > 0.0) || !std::isfinite(young) || !(poisson > -1.0 && poisson < 0.5))
        throw std::runtime_error("creep material requires E > 0 and -1 < nu < 0.5");
    if (!(A >= 0.0) || !std::isfinite(A) || !(N > 0.0) || !std::isfinite(N) || !(M > -1.0) || !std::isfinite(M))
        throw std::runtime_error("creep material requires A >= 0, N > 0, and M > -1");
    ChMaterial3DStressCreep::CreepLaw claw;
    switch (law) {
        case 0: claw = ChMaterial3DStressCreep::CreepLaw::Norton; break;
        case 1: claw = ChMaterial3DStressCreep::CreepLaw::TimeHardening; break;
        case 2: claw = ChMaterial3DStressCreep::CreepLaw::StrainHardening; break;
        default: throw std::runtime_error("unknown creep law (expected 0=Norton, 1=TimeHardening, 2=StrainHardening)");
    }
    auto mat = chrono_types::make_shared<ChMaterial3DStressCreep>(young, poisson, A, N, M, claw);
    mat->SetDensity(rho);
    mat->SetStepEndTime(0.0);
    if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        d->material = mat;
    } else if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        td->material_thermalstress->material_stress = mat;
        td->material_thermalstress->SetDensity(rho);
    } else {
        throw std::runtime_error("creep material requires a multiphysics deformation solid");
    }
    // OmpSys::ApplyTimeLoads(t_n + h) runs right before DoStepDynamics(h) in omp_step and at t0 in omp_static:
    // updating SetStepEndTime(t_end) automatically supplies exact [t_committed, t_end] intervals with dt = 0 at t0.
    s->prestep.push_back([mat](double t_end) { mat->SetStepEndTime(t_end); });
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_creep_strain(OmpSys* s, int solid, double* out, int max) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    ChMaterial3DStress* raw_mat = nullptr;
    if (d)
        raw_mat = d->material.get();
    else if (td && td->material_thermalstress)
        raw_mat = td->material_thermalstress->material_stress.get();
    if (!dynamic_cast<ChMaterial3DStressCreep*>(raw_mat))
        return 0;
    const int n = std::min((int)ms.elems.size(), std::max(0, max));
    if (n == 0 || !out)
        return n;
    for (int e = 0; e < n; ++e) {
        out[e] = 0.0;
        std::vector<std::unique_ptr<ChFieldData>>* pts = nullptr;
        if (d)
            pts = &d->ElementData(ms.elems[(size_t)e]).matpoints_data;
        else if (td)
            pts = &td->ElementData(ms.elems[(size_t)e]).matpoints_data;
        if (!pts || pts->empty())
            continue;
        double sum = 0.0;
        for (auto& pt : *pts) {
            if (auto* cd = dynamic_cast<ChFieldDataCreep*>(pt.get()))
                sum += cd->GetAccumulatedCreepStrain();
        }
        out[e] = sum / (double)pts->size();
    }
    return n;
    OMP_CATCH(-1)
}

int omp_mp_creep_strain_max(OmpSys* s, int solid, double* out_max_eq) {
    OMP_TRY
    if (out_max_eq)
        *out_max_eq = 0.0;
    auto& ms = GetMp(s, solid);
    auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    double mx = 0.0;
    for (auto& el : ms.elems) {
        std::vector<std::unique_ptr<ChFieldData>>* pts = nullptr;
        if (d)
            pts = &d->ElementData(el).matpoints_data;
        else if (td)
            pts = &td->ElementData(el).matpoints_data;
        if (!pts)
            continue;
        for (auto& pt : *pts) {
            if (auto* cd = dynamic_cast<ChFieldDataCreep*>(pt.get()))
                mx = std::max(mx, cd->GetAccumulatedCreepStrain());
        }
    }
    if (out_max_eq)
        *out_max_eq = mx;
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_signorini_add(OmpSys* s, int solid, double rho, double c10, double c01, double c20, double kappa) {
    OMP_TRY
    auto& ms = GetMp(s, solid);
    if (!(rho > 0.0) || !std::isfinite(rho))
        throw std::runtime_error("Signorini material requires positive density");
    if (!(kappa > 0.0) || !std::isfinite(kappa))
        throw std::runtime_error("Signorini material requires positive bulk modulus kappa");
    if (!std::isfinite(c10) || !std::isfinite(c01) || !std::isfinite(c20))
        throw std::runtime_error("Signorini material coefficients C10, C01, C20 must be finite");
    auto mat = chrono_types::make_shared<ChMaterial3DStressSignorini>(c10, c01, c20, kappa);
    mat->SetDensity(rho);
    if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        d->material = mat;
    } else {
        throw std::runtime_error("Signorini hyperelastic material requires a multiphysics deformation solid");
    }
    ms.hyperelastic = true;
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"
