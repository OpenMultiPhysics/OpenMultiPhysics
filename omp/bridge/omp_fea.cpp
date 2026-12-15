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
#include <vector>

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
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/physics/ChLinkMate.h"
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
                }
            }
            esec->SetRayleighDampingAlpha(alpha);
            esec->SetRayleighDampingBeta(beta);
        } else if (code == OMP_ELEM_BEAM_TIMOSHENKO) {
            DampingCoefficients dc;
            dc.bt = dc.bx = dc.by = dc.bz = beta;
            dc.alpha = alpha;
            double k = circ ? 0.9 : 5.0 / 6.0;
            auto sec = chrono_types::make_shared<ChBeamSectionTimoshenkoAdvancedGeneric>(E * A, G * Jt,E * Iy, E * Iz, k * G * A, k * G * A, dc, 0, 0, 0, 0, 0,
                                                                                       rho * A, rho * Iy, rho * Iz, 0, 0, 0, 0);
            tsec = chrono_types::make_shared<ChBeamSectionTaperedTimoshenkoAdvancedGeneric>();
            tsec->SetSectionA(sec);
            tsec->SetSectionB(sec);
        } else if (code == OMP_ELEM_BEAM_TIMOSHENKO_FPM) {
            double k = circ ? 0.9 : 5.0 / 6.0;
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
            sec->SetRayleighDampingBeta(beta);
            sec->SetRayleighDampingAlpha(alpha);
            fsec = chrono_types::make_shared<ChBeamSectionTaperedTimoshenkoAdvancedGenericFPM>();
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
// scalar of a stress tensor: 0 von Mises, 1 max principal, 2 min principal, 3 mean hydrostatic
double StressScalar(const ChStressTensor<>& st, int what) {
    if (what == 0)
        return st.GetEquivalentVonMises();
    if (what == 3)
        return st.GetEquivalentMeanHydrostatic();
    ChMatrix33<> A;
    st.ConvertToMatrix(A);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(A, Eigen::EigenvaluesOnly);
    auto ev = es.eigenvalues();  // ascending
    return what == 1 ? ev(2) : ev(0);
}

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

namespace {
// stress tensor(s) of one element (up to 8): corotational solids at their centre; BST shells (top and
// bottom surfaces) and Reissner shells (top and bottom at each integration point) as plane stress
// from the membrane forces n and bending moments m per unit length
int ElementStress(const std::shared_ptr<ChElementBase>& e, ChStressTensor<> st[8]) {
    if (auto t4 = std::dynamic_pointer_cast<ChElementTetraCorot_4>(e)) {
        st[0] = t4->GetStress();
        return 1;
    }
    if (auto t10 = std::dynamic_pointer_cast<ChElementTetraCorot_10>(e)) {
        st[0] = t10->GetStress(0.25, 0.25, 0.25, 0.25);
        return 1;
    }
    if (auto h8 = std::dynamic_pointer_cast<ChElementHexaCorot_8>(e)) {
        st[0] = h8->GetStress(0, 0, 0);
        return 1;
    }
    if (auto h20 = std::dynamic_pointer_cast<ChElementHexaCorot_20>(e)) {
        st[0] = h20->GetStress(0, 0, 0);
        return 1;
    }
    if (auto b = std::dynamic_pointer_cast<ChElementShellBST>(e)) {
        double t = b->GetThickness();
        if (t <= 0)
            return 0;
        RefreshInternalForces(e);  // n and m are cached by the internal-force evaluation
        for (int k = 0; k < 2; k++) {
            double sg = k == 0 ? 1.0 : -1.0;
            st[k].setZero();
            st[k].XX() = b->n.x() / t + sg * 6.0 * b->m.x() / (t * t);
            st[k].YY() = b->n.y() / t + sg * 6.0 * b->m.y() / (t * t);
            st[k].SetXY(b->n.z() / t + sg * 6.0 * b->m.z() / (t * t));
        }
        return 2;
    }
    if (auto r4 = std::dynamic_pointer_cast<ChElementShellReissner4>(e)) {
        // resultants per unit length at the 4 integration points, local frame (u, v, normal):
        // stress_i = [n_u | n_v | m_u | m_v]; M11 = m_u.y, M22 = −m_v.x, M12 = (m_v.y − m_u.x) / 2
        double t = r4->GetThickness();
        if (t <= 0)
            return 0;
        RefreshInternalForces(e);  // stress_i is cached by the internal-force evaluation
        int ns = 0;
        for (int i = 0; i < ChElementShellReissner4::NUMIP; i++) {
            const auto& r = r4->stress_i[i];
            double n11 = r(0), n22 = r(4), n12 = 0.5 * (r(1) + r(3));
            double m11 = r(7), m22 = -r(9), m12 = 0.5 * (r(10) - r(6));
            for (int k = 0; k < 2; k++) {
                double sg = (k == 0 ? 6.0 : -6.0) / (t * t);
                st[ns].setZero();
                st[ns].XX() = n11 / t + sg * m11;
                st[ns].YY() = n22 / t + sg * m22;
                st[ns].SetXY(n12 / t + sg * m12);
                ns++;
            }
        }
        return ns;
    }
    return 0;
}
}  // namespace

// Stress scalar of one multiphysics element (see StressScalar: 0 von Mises, 1 max / 2 min principal, 3 mean
// hydrostatic), the most critical over its material points: the Cauchy stress σ = F·S·Fᵀ / det F from the
// 2nd Piola-Kirchhoff stress S and the deformation gradient F stored at every material point by
// the internal-force evaluation, which is repeated here so that they belong to the current state. 0 for
// purely thermal parts.
double MpElementStressScalar(MpSolid& ms, const std::shared_ptr<ChFieldElement>& el, int what) {
    ChVectorDynamic<> Fi;
    if (!MpElementLoads(ms, el, Fi))
        return 0;
    double v = 0;
    bool first = true;
    auto take = [&](const ChMatrix33d& F, const ChStressTensor<>& S_pk2) {
        ChMatrix33d S;
        S_pk2.ConvertToMatrix(S);
        double J = F.determinant();
        if (std::abs(J) < 1e-12)
            return;
        ChMatrix33d sig = (1.0 / J) * F * S * F.transpose();
        ChStressTensor<> st;
        st.ConvertFromMatrix(sig);
        double x = StressScalar(st, what);
        if (first || (what == 0 && x > v) || (what == 1 && x > v) || (what == 2 && x < v) || (what == 3 && std::abs(x) > std::abs(v)))
            v = x;
        first = false;
    };
    if (auto m = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        for (auto& a : m->ElementData(el).matpoints_data_aux)
            take(a.F, a.S_pk2);
    } else if (auto m = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        for (auto& a : m->ElementData(el).matpoints_data_aux)
            take(a.F, a.S_pk2);
    }
    return v;
}

extern "C" {

// part >= 0: an FE part (s->parts); part < 0: the multiphysics solid −part − 1
int omp_fe_part_stress_kind(OmpSys* s, int part, int what, double* out, int max) {
    if (part < 0) {
        try {
            auto& ms = GetMp(s, -part - 1);
            int n = std::min((int)ms.elems.size(), max);
            // the elements get their node states when the system is initialized: no stress before (model preview)
            bool ready = s->sys.IsInitialized();
            for (int i = 0; i < n; i++) {
                double v = 0;
                try {
                    if (ready)
                        v = MpElementStressScalar(ms, ms.elems[i], what);
                } catch (...) {
                }
                out[i] = v;
            }
            return n;
        } catch (...) {
            return 0;
        }
    }
    if (part >= (int)s->parts.size())
        return 0;
    auto& p = s->parts[part];
    int n = std::min((int)p.elems.size(), max);
    for (int i = 0; i < n; i++) {
        double v = 0;
        try {
            ChStressTensor<> st[8];
            int ns = ElementStress(p.elems[i], st);
            for (int k = 0; k < ns; k++) {
                double x = StressScalar(st[k], what);
                // the most critical surface: largest von Mises / σ1, smallest σ3, largest |σm|
                if (k == 0 || (what == 0 && x > v) || (what == 1 && x > v) || (what == 2 && x < v) ||
                    (what == 3 && std::abs(x) > std::abs(v)))
                    v = x;
            }
        } catch (...) {
        }
        out[i] = v;
    }
    return n;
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

static void IgaSectionCuts(OmpSys* s,
                           const std::vector<std::shared_ptr<ChElementBeamIGA>>& igas,
                           const std::function<void(const ChVector3d&, const ChVector3d&)>& on_cut) {
    if (igas.empty())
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
        on_cut(fl, ml);
    }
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

// Peak stress of an IGA beam part from the cut force N (x) and the moment about the section z
// axis over all nodal equilibrium section cuts: max |N/A ± Mz c/I|.
double omp_beam_stress(OmpSys* s, int part, double c, double area, double inertia) {
    if (part < 0 || part >= (int)s->parts.size())
        return std::nan("");
    std::vector<std::shared_ptr<ChElementBeamIGA>> igas;
    for (auto& e : s->parts[part].elems) {
        if (auto b = std::dynamic_pointer_cast<ChElementBeamIGA>(e))
            igas.push_back(b);
    }
    if (igas.empty())
        return std::nan("");
    double mx = 0;
    try {
        IgaSectionCuts(s, igas, [&](const ChVector3d& fl, const ChVector3d& ml) {
            double sn = fl.x() / area;
            double sb = ml.z() * c / inertia;
            mx = std::max(mx, std::max(std::abs(sn + sb), std::abs(sn - sb)));
        });
    } catch (...) {
        return std::nan("");
    }
    return mx;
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
