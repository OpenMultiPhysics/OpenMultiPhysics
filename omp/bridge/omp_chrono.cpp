// =============================================================================
// omp_chrono — core lifecycle, OmpSys implementation, time functions,
// monitors, adaptive stepping, checkpointing, activity probe, analytical
// coasting, and visual shape export.
//
// Subsystem translation units in this bridge:
//   * omp_bodies.cpp     — rigid bodies, heightfields, contacts, energy, particles
//   * omp_links.cpp      — joints, springs, motors, shafts, drivelines, custom loads
//   * omp_fea.cpp        — FEA beams/shells/solids, multiphysics, electrostatics
//   * omp_solvers.cpp    — direct/VI solvers, integrators, contact models, statics
//   * omp_modal_freq.cpp — modal analysis, frequency response, buckling, arc-length
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "chrono/ChVersion.h"
#include "chrono/assets/ChVisualModel.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCapsule.h"
#include "chrono/assets/ChVisualShapeCone.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeEllipsoid.h"
#include "chrono/assets/ChVisualShapeModelFile.h"
#include "chrono/assets/ChVisualShapeSphere.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/collision/ChCollisionSystem.h"
#include "chrono/core/ChDataPath.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzP.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/input_output/ChCheckpointASCII.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChContactMaterialNSC.h"
#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono/physics/ChConveyor.h"
#include "chrono/physics/ChFeeder.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChShaftsCouple.h"
#include "chrono/physics/ChShaftsPlanetary.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepper.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono_vehicle/ChVehicleDataPath.h"
#ifdef OMP_HAVE_MULTICORE
#include "chrono_multicore/physics/ChSystemMulticore.h"
#endif

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;
using namespace omp;

namespace omp {

// Rotation whose Z axis is `axis` (absolute).
ChQuaterniond QuatZ(const ChVector3d& axis_in) {
    ChVector3d z = axis_in.Length() > 1e-14 ? axis_in.GetNormalized() : ChVector3d(0, 0, 1);
    ChVector3d h = std::abs(z.x()) < 0.9 ? ChVector3d(1, 0, 0) : ChVector3d(0, 1, 0);
    ChVector3d y = Vcross(z, h).GetNormalized();
    ChVector3d x = Vcross(y, z).GetNormalized();
    ChMatrix33<> R(x, y, z);
    return R.GetQuaternion();
}

std::shared_ptr<ChContactMaterialSMC> SmcMat(double friction, double restitution, double young, double rolling, double spinning) {
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetFriction((float)friction);
    mat->SetRollingFriction((float)rolling);
    mat->SetSpinningFriction((float)spinning);
    mat->SetRestitution((float)restitution);
    mat->SetYoungModulus((float)(young > 0 ? young : 2e7));
    return mat;
}

std::shared_ptr<ChBody> AsBody(std::shared_ptr<ChBodyFrame> f, const char* what) {
    auto b = std::dynamic_pointer_cast<ChBody>(f);
    if (!b)
        throw std::runtime_error(std::string(what) + " needs rigid bodies (or ground) on both sides, not FEA nodes");
    return b;
}

// A constraint between two immovable bodies (fixed bodies or the ground) has nothing to act on: its rows would be
// empty (zero Jacobian) and its reaction is zero. Such links are not added to the system; their items stay so that
// the reaction and relative-motion channels read 0.
bool Immovable(const std::shared_ptr<ChBodyFrame>& a, const std::shared_ptr<ChBodyFrame>& b) {
    auto fixed = [](const std::shared_ptr<ChBodyFrame>& f) {
        auto bd = std::dynamic_pointer_cast<ChBody>(f);
        return bd && bd->IsFixed();
    };
    return fixed(a) && fixed(b);
}

bool CheckPlasticity(OmpSys* s) {
    if (!s)
        return false;
    if (s->has_plasticity)
        return true;
    if (s->mp.empty() || s->plasticity_checked)
        return false;
    for (auto& ms : s->mp) {
        if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
            if (dynamic_cast<ChMaterial3DStressPlasticJ2*>(d->material.get())) {
                s->has_plasticity = true;
                break;
            }
        } else if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
            if (td->material_thermalstress &&
                dynamic_cast<ChMaterial3DStressPlasticJ2*>(td->material_thermalstress->material_stress.get())) {
                s->has_plasticity = true;
                break;
            }
        }
    }
    s->plasticity_checked = true;
    return s->has_plasticity;
}

bool IsMultiIterImplicit(const std::shared_ptr<ChTimestepper>& ts) {
    if (!ts)
        return false;
    auto ty = ts->GetType();
    return ty == ChTimestepper::Type::HHT || ty == ChTimestepper::Type::EULER_IMPLICIT ||
           ty == ChTimestepper::Type::NEWMARK;
}

void ApplyImplicitAdaptSettings(OmpSys* s, const OmpAdaptState& st) {
    if (!s || s->multicore)
        return;
    auto ts = s->sys.GetTimestepper();
    auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(ts);
    if (!ti)
        return;
    if (IsMultiIterImplicit(ts)) {
        ti->SetJacobianUpdateMethod(st.auto_jacobian ? ChTimestepperImplicit::JacobianUpdate::AUTOMATIC
                                                     : ChTimestepperImplicit::JacobianUpdate::EVERY_STEP);
    }
    ti->SetStepControl(st.step_control);
}

// Maximum committed equivalent plastic strain across all material points of all multiphysics J2 solids.
double ComputeMaxPlasticStrain(OmpSys* s) {
    double max_peeq = 0.0;
    if (!s)
        return 0.0;
    for (auto& ms : s->mp) {
        auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
        auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
        if (!d && !td)
            continue;
        for (auto& el : ms.elems) {
            std::vector<std::unique_ptr<ChFieldData>>* pts = nullptr;
            if (d)
                pts = &d->ElementData(el).matpoints_data;
            else if (td)
                pts = &td->ElementData(el).matpoints_data;
            if (!pts)
                continue;
            for (auto& pt : *pts) {
                if (auto* pd = dynamic_cast<ChFieldDataPlasticJ2*>(pt.get())) {
                    double a = pd->GetAccumulatedPlasticStrain();
                    if (std::isfinite(a))
                        max_peeq = std::max(max_peeq, a);
                }
            }
        }
    }
    return max_peeq;
}

void SyncSolverForStep(OmpSys* s, double h);
void ResetSolverCache(OmpSys* s);
bool HasReusableDirectFactor(OmpSys* s);

}  // namespace omp

namespace {

class OmpLiveFunction : public ChFunction {
  public:
    std::shared_ptr<ChFunction> base;
    bool override_on = false;
    double value = 0.0;
    double deriv = 0.0;

    explicit OmpLiveFunction(std::shared_ptr<ChFunction> b) : base(std::move(b)) {}
    OmpLiveFunction(const OmpLiveFunction& other)
        : ChFunction(other), base(other.base), override_on(other.override_on), value(other.value), deriv(other.deriv) {}

    ChFunction* Clone() const override { return new OmpLiveFunction(*this); }

    double GetVal(double x) const override {
        return override_on ? value : (base ? base->GetVal(x) : 0.0);
    }
    double GetDer(double x) const override {
        return override_on ? deriv : (base ? base->GetDer(x) : 0.0);
    }
    double GetDer2(double x) const override {
        return override_on ? 0.0 : (base ? base->GetDer2(x) : 0.0);
    }
    double GetDer3(double x) const override {
        return override_on ? 0.0 : (base ? base->GetDer3(x) : 0.0);
    }
};

struct OmpContactVelProbe : public ChContactContainer::ReportContactCallback {
    double max_vn = 0.0;
    bool OnReportContact(const ChVector3d& pA, const ChVector3d& pB, const ChMatrix33<>& plane_coord, double, double,
                         const ChVector3d&, const ChVector3d&, ChContactable* objA, ChContactable* objB,
                         int) override {
        ChVector3d n = plane_coord.GetAxisX();
        ChVector3d vA = objA ? objA->GetContactPointSpeed(pA) : VNULL;
        ChVector3d vB = objB ? objB->GetContactPointSpeed(pB) : VNULL;
        double vn = std::abs((vA - vB).Dot(n));
        if (std::isfinite(vn))
            max_vn = std::max(max_vn, vn);
        return true;
    }
};

}  // namespace

// ---------------------------------------------------------------------------- OmpSys

#ifdef OMP_HAVE_MULTICORE
// ChSystemMulticoreSMC exposing the one-time initialization (protected in ChSystem)
class OmpChSystemMulticoreSMC : public ChSystemMulticoreSMC {
  public:
    using ChSystem::Initialize;
};
#endif

static ChSystem* MakeSystem(bool use_nsc, bool multicore) {
#ifdef OMP_HAVE_MULTICORE
    if (multicore) {
        if (use_nsc)
            return new ChSystemMulticoreNSC();
        return new OmpChSystemMulticoreSMC();
    }
#else
    (void)multicore;
#endif
    return use_nsc ? static_cast<ChSystem*>(new omp::OmpChSystemNSC()) : static_cast<ChSystem*>(new omp::OmpChSystemSMC());
}

OmpSys::OmpSys(bool use_nsc, bool use_multicore)
    : owned(MakeSystem(use_nsc, use_multicore)),
      sys(*owned),
      nsc(use_nsc),
      multicore(use_multicore),
      default_envelope(use_nsc ? 0.03 : 0.0),
      default_margin(0.01),
      adapt(std::make_unique<OmpAdaptState>()) {
    // Enable modified-Newton JacobianUpdate::AUTOMATIC by default on constant-dt multi-iteration
    // implicit integrators (HHT, Newmark, EulerImplicit) even in fixed-step mode; Chrono
    // automatically refactors whenever convergence degrades, and omp_step forces a refresh on dt changes.
    adapt->auto_jacobian = true;
#ifndef OMP_HAVE_MULTICORE
    multicore = false;
#endif
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
#ifdef OMP_HAVE_MULTICORE
    if (multicore) {
        // ChSystemMulticore brings its own collision system (ChCollisionSystemMulticore),
        // iterative solver and half-implicit integrator
        sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
        auto* mc = static_cast<ChSystemMulticore*>(&sys);
        auto* st = mc->GetSettings();
        st->solver.tolerance = 1e-4;
        st->solver.max_iteration_bilateral = 100;
        st->solver.clamp_bilaterals = false;
        st->solver.bilateral_clamp_speed = 1e8;
        st->collision.narrowphase_algorithm = ChNarrowphase::Algorithm::HYBRID;
        st->collision.broadphase_grid = ChBroadphase::GridType::FIXED_DENSITY;
        st->collision.grid_density = 5;
        if (use_nsc) {
            st->solver.solver_mode = SolverMode::SLIDING;
            st->solver.max_iteration_normal = 0;
            st->solver.max_iteration_sliding = 100;
            st->solver.max_iteration_spinning = 0;
            st->solver.alpha = 0;
            st->solver.contact_recovery_speed = 10;
            static_cast<ChSystemMulticoreNSC*>(mc)->ChangeSolverType(SolverType::APGD);
        } else {
            st->solver.contact_force_model = ChSystemSMC::Hertz;
            st->solver.tangential_displ_mode = ChSystemSMC::TangentialDisplacementModel::OneStep;
            st->solver.use_material_properties = true;
        }
        return;
    }
#endif
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    auto solver = chrono_types::make_shared<ChSolverSparseLU>();
    solver->UseSparsityPatternLearner(true);
    solver->LockSparsityPattern(false);
    sys.SetSolver(solver);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
}

OmpSys::~OmpSys() = default;

std::shared_ptr<ChContactMaterial> OmpSys::Mat(double friction, double restitution, double young, double rolling, double spinning) {
    if (nsc) {
        auto m = chrono_types::make_shared<ChContactMaterialNSC>();
        m->SetFriction((float)friction);
        m->SetRollingFriction((float)rolling);
        m->SetSpinningFriction((float)spinning);
        m->SetRestitution((float)restitution);
        return m;
    }
    return SmcMat(friction, restitution, young, rolling, spinning);
}

// Broadphase filter fallback for mobile welded rigid-body clusters that cannot be assigned a
// dedicated collision family (when more than 13 mobile welded clusters exist or a member already
// uses a custom collision family). Chains to any previously registered BroadphaseCallback.
class WeldedClusterBroadphaseCallback : public ChCollisionSystem::BroadphaseCallback {
  public:
    WeldedClusterBroadphaseCallback(std::unordered_map<const ChContactable*, int> clusters,
                                    std::shared_ptr<ChCollisionSystem::BroadphaseCallback> prev)
        : m_clusters(std::move(clusters)), m_prev(std::move(prev)) {}

    bool OnBroadphase(ChCollisionModel* modelA, ChCollisionModel* modelB) override {
        if (modelA && modelB) {
            auto itA = m_clusters.find(modelA->GetContactable());
            if (itA != m_clusters.end()) {
                auto itB = m_clusters.find(modelB->GetContactable());
                if (itB != m_clusters.end() && itA->second == itB->second)
                    return false;
            }
        }
        return m_prev ? m_prev->OnBroadphase(modelA, modelB) : true;
    }

  private:
    std::unordered_map<const ChContactable*, int> m_clusters;
    std::shared_ptr<ChCollisionSystem::BroadphaseCallback> m_prev;
};

// Rigidly welded bodies (connected through a chain of active 6-DOF fixed joints or fully fixed
// supports) cannot move relative to each other, so any overlap between them is unphysical internal
// self-collision that fights the weld constraint (and under SMC generates spurious penetration
// forces and spin-braking torque).
//   * Immobile clusters (containing a fixed body) share collision family 14 (the family of
//     Chrono::Vehicle's rigid terrain), which does not self-collide; mobile bodies still collide
//     with them.
//   * Mobile clusters with >= 2 colliding bodies each receive a distinct unused collision family
//     in [1, 13] with self-collision disabled (O(1) broadphase culling in both Bullet and
//     Chrono::Multicore), falling back to WeldedClusterBroadphaseCallback if no unused family
//     remains or a member already uses a custom family.
static void SeparateWeldedBodies(ChSystem& sys) {
    const int kImmobileFamily = 14;
    std::map<ChBody*, ChBody*> parent;
    auto find = [&](ChBody* b) {
        auto it = parent.find(b);
        if (it == parent.end()) {
            parent[b] = b;
            return b;
        }
        ChBody* r = b;
        while (parent[r] != r)
            r = parent[r];
        while (parent[b] != r) {
            ChBody* next = parent[b];
            parent[b] = r;
            b = next;
        }
        return r;
    };
    for (auto& l : sys.GetLinks()) {
        bool is_weld = false;
        ChBody* b1 = nullptr;
        ChBody* b2 = nullptr;
        if (auto mate = std::dynamic_pointer_cast<ChLinkMateGeneric>(l)) {
            if (mate->IsActive() && mate->IsConstrainedX() && mate->IsConstrainedY() && mate->IsConstrainedZ() &&
                mate->IsConstrainedRx() && mate->IsConstrainedRy() && mate->IsConstrainedRz()) {
                is_weld = true;
                b1 = dynamic_cast<ChBody*>(mate->GetBody1());
                b2 = dynamic_cast<ChBody*>(mate->GetBody2());
            }
        } else if (auto lock = std::dynamic_pointer_cast<ChLinkLockLock>(l)) {
            if (lock->IsActive()) {
                is_weld = true;
                b1 = dynamic_cast<ChBody*>(lock->GetBody1());
                b2 = dynamic_cast<ChBody*>(lock->GetBody2());
            }
        }
        if (is_weld && b1 && b2)
            parent[find(b1)] = find(b2);
    }

    std::set<ChBody*> fixed_roots;
    for (auto& b : sys.GetBodies())
        if (b->IsFixed())
            fixed_roots.insert(find(b.get()));

    // Immobile welded bodies -> family 14, no self-collision.
    for (auto& b : sys.GetBodies()) {
        if (!fixed_roots.count(find(b.get())))
            continue;
        auto model = b->GetCollisionModel();
        if (!model || model->GetFamily() != 0)
            continue;
        model->SetFamily(kImmobileFamily);
        model->DisallowCollisionsWith(kImmobileFamily);
    }

    // Group mobile colliding bodies by welded cluster root.
    std::map<ChBody*, std::vector<ChBody*>> mobile_clusters;
    for (auto& b : sys.GetBodies()) {
        ChBody* root = find(b.get());
        if (fixed_roots.count(root))
            continue;
        if (!b->IsCollisionEnabled() || !b->GetCollisionModel())
            continue;
        mobile_clusters[root].push_back(b.get());
    }

    // Collect families in [1, 13] that are unused and allowed by every existing collision model.
    int available_mask = 0x3FFE;  // bits 1..13 (0 = default, 14 = immobile)
    for (auto& b : sys.GetBodies()) {
        auto model = b->GetCollisionModel();
        if (!model)
            continue;
        int fam = model->GetFamily();
        if (fam > 0 && fam < kImmobileFamily)
            available_mask &= ~(1 << fam);
        available_mask &= static_cast<int>(model->GetFamilyMask());
    }

    std::unordered_map<const ChContactable*, int> fallback_clusters;
    int next_cluster_id = 0;
    for (auto& kv : mobile_clusters) {
        auto& members = kv.second;
        if (members.size() < 2)
            continue;
        bool all_default = true;
        for (ChBody* b : members) {
            auto model = b->GetCollisionModel();
            if (model->GetFamily() != 0 || model->GetFamilyMask() != 0x7FFF) {
                all_default = false;
                break;
            }
        }
        int chosen_family = -1;
        if (all_default) {
            for (int f = 1; f < kImmobileFamily; ++f) {
                if (available_mask & (1 << f)) {
                    chosen_family = f;
                    available_mask &= ~(1 << f);
                    break;
                }
            }
        }
        if (chosen_family > 0) {
            for (ChBody* b : members) {
                auto model = b->GetCollisionModel();
                model->SetFamily(chosen_family);
                model->DisallowCollisionsWith(chosen_family);
            }
        } else {
            int cid = next_cluster_id++;
            for (ChBody* b : members)
                fallback_clusters[b] = cid;
        }
    }

    if (!fallback_clusters.empty() && sys.GetCollisionSystem()) {
        auto prev = sys.GetCollisionSystem()->GetBroadphaseCallback();
        sys.GetCollisionSystem()->RegisterBroadphaseCallback(
            chrono_types::make_shared<WeldedClusterBroadphaseCallback>(std::move(fallback_clusters), std::move(prev)));
    }
}

void OmpSys::InitializeSystem() {
    if (sys.IsInitialized())
        return;
    SeparateWeldedBodies(sys);
#ifdef OMP_HAVE_MULTICORE
    if (auto m = dynamic_cast<ChSystemMulticoreNSC*>(&sys)) {
        m->Initialize();
        return;
    }
    if (auto m = dynamic_cast<OmpChSystemMulticoreSMC*>(&sys)) {
        m->Initialize();
        return;
    }
#endif
    if (auto a = dynamic_cast<omp::OmpChSystemSMC*>(&sys))
        a->Initialize();
    else if (auto b = dynamic_cast<omp::OmpChSystemNSC*>(&sys))
        b->Initialize();
}

std::shared_ptr<ChBody> OmpSys::Ground() {
    if (!ground) {
        ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        ground->SetName("ground");
        sys.AddBody(ground);
    }
    return ground;
}

std::shared_ptr<ChBody> OmpSys::Body(int id) {
    if (id < 0)
        return Ground();
    if (id >= (int)bodies.size())
        throw std::runtime_error("invalid body id " + std::to_string(id));
    return bodies[id];
}

std::shared_ptr<ChBodyFrame> OmpSys::Frame(int kind, int id) {
    if (kind == OMP_REF_GROUND || id < 0)
        return Ground();
    if (kind == OMP_REF_BODY)
        return Body(id);
    if (id >= (int)nodes.size())
        throw std::runtime_error("invalid node id " + std::to_string(id));
    auto n = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nodes[id]);
    if (!n)
        throw std::runtime_error("node " + std::to_string(id) +
                                 " has no rotation: joints need a rigid body or a beam/shell node with rotations");
    return n;
}

std::shared_ptr<ChFunction> OmpSys::Fn(int id, double fallback) {
    if (id < 0 || id >= (int)funcs.size())
        return chrono_types::make_shared<ChFunctionConst>(fallback);
    return funcs[id];
}

std::shared_ptr<ChShaft> OmpSys::Shaft(int id) {
    if (id < 0 || id >= (int)shafts.size())
        throw std::runtime_error("invalid shaft id " + std::to_string(id));
    return shafts[id];
}

std::shared_ptr<ChLoadContainer> OmpSys::Loads() {
    if (!loads) {
        loads = chrono_types::make_shared<ChLoadContainer>();
        sys.Add(loads);
    }
    return loads;
}

int OmpSys::AddItem(ItemKind k, int sub, std::shared_ptr<ChPhysicsItem> obj) {
    Item it;
    it.kind = k;
    it.subtype = sub;
    it.obj = obj;
    items.push_back(it);
    return (int)items.size() - 1;
}

static omp::NodeKind ClassifyNode(const ChNodeFEAbase* n) {
    if (!n)
        return omp::NodeKind::Other;
    if (dynamic_cast<const ChNodeFEAxyzrot*>(n))
        return omp::NodeKind::XyzRot;
    if (dynamic_cast<const ChNodeFEAxyz*>(n))
        return omp::NodeKind::Xyz;
    if (dynamic_cast<const ChNodeFEAxyzP*>(n))
        return omp::NodeKind::XyzP;
    return omp::NodeKind::Other;
}

void OmpSys::SyncBodyFlags() {
    while (body_is_aux_ref.size() < bodies.size()) {
        const auto& b = bodies[body_is_aux_ref.size()];
        body_is_aux_ref.push_back(b && dynamic_cast<const ChBodyAuxRef*>(b.get()) != nullptr ? 1 : 0);
    }
}

bool OmpSys::BodyIsAuxRef(int id) {
    if (id < 0 || id >= (int)bodies.size())
        return false;
    if ((size_t)id >= body_is_aux_ref.size())
        SyncBodyFlags();
    return body_is_aux_ref[(size_t)id] != 0;
}

int OmpSys::AddBody(std::shared_ptr<ChBody> b) {
    if (body_is_aux_ref.size() < bodies.size())
        SyncBodyFlags();
    const uint8_t is_aux = (b && dynamic_cast<const ChBodyAuxRef*>(b.get()) != nullptr) ? 1 : 0;
    sys.AddBody(b);
    bodies.push_back(std::move(b));
    body_is_aux_ref.push_back(is_aux);
    return (int)bodies.size() - 1;
}

void OmpSys::SyncNodeKinds() {
    while (node_kinds.size() < nodes.size()) {
        const auto& n = nodes[node_kinds.size()];
        node_kinds.push_back(ClassifyNode(n.get()));
    }
}

int OmpSys::AddNode(std::shared_ptr<ChNodeFEAbase> n, omp::NodeKind kind) {
    if (node_kinds.size() < nodes.size())
        SyncNodeKinds();
    nodes.push_back(std::move(n));
    node_kinds.push_back(kind);
    return (int)nodes.size() - 1;
}

omp::NodeKind OmpSys::NodeKindOf(int id) {
    if (id < 0 || id >= (int)nodes.size())
        return omp::NodeKind::Other;
    if ((size_t)id >= node_kinds.size())
        SyncNodeKinds();
    return node_kinds[(size_t)id];
}

void OmpSys::ApplyTimeLoads(double t) {
    // nodal forces accumulate: reset every loaded node first
    if (node_kinds.size() < nodes.size())
        SyncNodeKinds();
    for (int n : loaded_nodes) {
        if (n < 0 || n >= (int)nodes.size())
            continue;
        switch (node_kinds[(size_t)n]) {
            case omp::NodeKind::XyzRot:
                static_cast<ChNodeFEAxyzrot*>(nodes[n].get())->SetForce(VNULL);
                break;
            case omp::NodeKind::Xyz:
                static_cast<ChNodeFEAxyz*>(nodes[n].get())->SetForce(VNULL);
                break;
            case omp::NodeKind::XyzP:
                static_cast<ChNodeFEAxyzP*>(nodes[n].get())->SetLoad(0);
                break;
            case omp::NodeKind::Other:
                break;
        }
    }
    for (auto& m : mp)
        if (m.df)
            for (int n : m.loaded)
                m.df->NodeData(m.nodes[n]).SetLoad(VNULL);
    for (auto& f : prestep)
        f(t);
    for (auto& f : loads_fn)
        f(t);
}

extern "C" {

OmpSys* omp_create(int nsc) {
    return omp_create_ex(nsc, 0, 0);
}

OmpSys* omp_create_ex(int nsc, int multicore, int threads) {
    try {
        auto* s = new OmpSys(nsc != 0, multicore != 0);
        // OpenMP threads of Chrono (FEA element loops, collision, Eigen); <= 0 = all cores
        int n = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency());
        s->threads = n;
        s->sys.SetNumThreads(n, n, n);
        return s;
    } catch (...) {
        return nullptr;
    }
}

int omp_multicore_available() {
#ifdef OMP_HAVE_MULTICORE
    return 1;
#else
    return 0;
#endif
}

int omp_is_multicore(OmpSys* s) {
    return (s && s->multicore) ? 1 : 0;
}

void omp_set_cancel(OmpSys* s, const unsigned char* flag) {
    static_assert(sizeof(std::atomic<unsigned char>) == 1 && std::atomic<unsigned char>::is_always_lock_free, "atomic byte");
    if (!s)
        return;
    s->cancel = reinterpret_cast<const std::atomic<unsigned char>*>(flag);
}

void omp_destroy(OmpSys* s) {
    try {
        delete s;
    } catch (...) {
    }
}

const char* omp_last_error(const OmpSys* s) {
    return s ? s->err.c_str() : "null system";
}

const char* omp_chrono_version(void) {
    return CHRONO_VERSION;
}

int omp_bridge_abi_version(void) {
    return OMP_BRIDGE_ABI_VERSION;
}

void omp_set_gravity(OmpSys* s, const double g[3]) {
    if (!s || !g)
        return;
    omp_guarded(s, [&]() { s->sys.SetGravitationalAcceleration(V(g)); });
}

void omp_set_data_path(const char* path) {
    try {
        std::string p(path ? path : "");
        if (!p.empty() && p.back() != '/')
            p += '/';
        SetChronoDataPath(p);
        chrono::vehicle::SetVehicleDataPath(p + "vehicle/");
    } catch (...) {
    }
}

// ---------------------------------------------------------------------------- functions

int omp_function(OmpSys* s, int kind, const double* p, int np) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    std::shared_ptr<ChFunction> f;
    switch (kind) {
        case 0:
            f = chrono_types::make_shared<ChFunctionConst>(P(0));
            break;
        case 1:
            f = chrono_types::make_shared<ChFunctionRamp>(P(0), P(1));
            break;
        case 2:
            f = chrono_types::make_shared<ChFunctionSine>(P(0, 1.0), P(1, 1.0), P(2), P(3));
            break;
        case 3:
            f = chrono_types::make_shared<ChFunctionSineStep>(ChVector2d(P(0), P(1)), ChVector2d(P(2, 1.0), P(3, 1.0)));
            break;
        case 4: {
            auto fi = chrono_types::make_shared<ChFunctionInterp>();
            for (int i = 0; i + 1 < np; i += 2)
                fi->AddPoint(p[i], p[i + 1], true);
            fi->SetExtrapolate(false);
            f = fi;
            break;
        }
        case 5: {
            auto fp = chrono_types::make_shared<ChFunctionPoly>();
            std::vector<double> c(p, p + np);
            if (c.empty())
                c.push_back(0.0);
            fp->SetCoefficients(c);
            f = fp;
            break;
        }
        case 6: {
            double ton = P(0), toff = P(1), v = P(2, 1.0);
            auto fs = chrono_types::make_shared<ChFunctionSequence>();
            if (ton > 0)
                fs->InsertFunct(chrono_types::make_shared<ChFunctionConst>(0.0), ton);
            fs->InsertFunct(chrono_types::make_shared<ChFunctionConst>(v), std::max(toff - ton, 1e-12));
            fs->InsertFunct(chrono_types::make_shared<ChFunctionConst>(0.0), 1e30);
            f = fs;
            break;
        }
        default:
            throw std::runtime_error("unknown function kind");
    }
    s->funcs.push_back(f);
    return (int)s->funcs.size() - 1;
    OMP_CATCH(-1)
}

double omp_function_eval(OmpSys* s, int fn, double t) {
    if (!s || fn < 0 || fn >= (int)s->funcs.size())
        return 1.0;
    return omp_guarded(s, 0.0, [&]() -> double { return s->funcs[fn]->GetVal(t); });
}

double omp_function_der(OmpSys* s, int fn, double t) {
    if (!s || fn < 0 || fn >= (int)s->funcs.size())
        return 0.0;
    return omp_guarded(s, 0.0, [&]() -> double { return s->funcs[fn]->GetDer(t); });
}

void omp_function_set_const(OmpSys* s, int fn, double v) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (fn < 0 || fn >= (int)s->funcs.size())
            return;
        if (auto c = std::dynamic_pointer_cast<ChFunctionConst>(s->funcs[fn]))
            c->SetConstant(v);
    });
}

int omp_function_wrap_live(OmpSys* s, int base_fn) {
    OMP_TRY
    std::shared_ptr<ChFunction> base;
    if (base_fn >= 0 && base_fn < (int)s->funcs.size())
        base = s->funcs[base_fn];
    else
        base = chrono_types::make_shared<ChFunctionConst>(0.0);
    auto f = chrono_types::make_shared<OmpLiveFunction>(std::move(base));
    s->funcs.push_back(f);
    return (int)s->funcs.size() - 1;
    OMP_CATCH(-1)
}

void omp_function_set_override(OmpSys* s, int fn, int enable, double v, double dv) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (fn < 0 || fn >= (int)s->funcs.size())
            return;
        if (auto live = std::dynamic_pointer_cast<OmpLiveFunction>(s->funcs[fn])) {
            live->override_on = (enable != 0);
            live->value = v;
            live->deriv = dv;
        }
    });
}

int omp_monitor_add(OmpSys* s, int kind, int id, const int* nodes, int n) {
    OMP_TRY
    Monitor mon;
    mon.kind = kind;
    mon.solid = id;
    if (kind == 0 || kind == 1) {
        auto& ms = GetMp(s, id);
        std::set<ChNodeFEAbase*> want;
        for (int i = 0; i < n; i++) {
            if (nodes[i] < 0 || nodes[i] >= (int)ms.nodes.size())
                throw std::runtime_error("invalid node in monitor");
            want.insert(ms.nodes[nodes[i]].get());
        }
        for (auto& el : ms.elems) {
            std::vector<int> loc;
            for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                if (want.count(el->GetNode(k).get()))
                    loc.push_back((int)k);
            if (!loc.empty()) {
                mon.fel.push_back(el);
                mon.loc.push_back(loc);
            }
        }
    } else if (kind == 2) {
        std::set<ChNodeFEAbase*> want;
        for (int i = 0; i < n; i++) {
            if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
                throw std::runtime_error("invalid node in monitor");
            want.insert(s->nodes[nodes[i]].get());
        }
        for (auto& part : s->parts)
            for (auto& el : part.elems) {
                std::vector<int> loc;
                for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                    if (want.count(el->GetNode(k).get()))
                        loc.push_back((int)k);
                if (!loc.empty()) {
                    mon.el.push_back(el);
                    mon.el_mesh.push_back(part.mesh);
                    mon.loc.push_back(loc);
                }
            }
    } else if (kind == 3) {
        s->Shaft(id);  // validates the id
    } else {
        throw std::runtime_error("unknown monitor kind");
    }
    s->monitors.push_back(std::move(mon));
    return (int)s->monitors.size() - 1;
    OMP_CATCH(-1)
}

int omp_monitor_get(OmpSys* s, int mon, double* out, int max) {
    if (mon < 0 || mon >= (int)s->monitors.size() || max < 1)
        return 0;
    auto& m = s->monitors[mon];
    try {
        switch (m.kind) {
            case 0:
            case 1: {
                if (!s->sys.IsInitialized())
                    return 0;  // element loads need the node states set at system initialization
                auto& ms = GetMp(s, m.solid);
                double sum[3] = {0, 0, 0};
                bool ok = true;
                auto eval = [&](double* res) {
                    for (int c = 0; c < 3; c++)
                        res[c] = 0;
                    ChVectorDynamic<> Fi;
                    for (size_t e = 0; e < m.fel.size(); e++) {
                        if (!MpElementLoads(ms, m.fel[e], Fi)) {
                            ok = false;
                            return;
                        }
                        int nn = (int)m.fel[e]->GetNumNodes();
                        for (int k : m.loc[e]) {
                            if (m.kind == 0) {
                                // temperature block first (thermal and thermo-elastic parts)
                                if (k < Fi.size())
                                    res[0] -= Fi(k);
                            } else {
                                int o = ms.tf ? nn + 3 * k : 3 * k;
                                if (o + 2 < Fi.size())
                                    for (int c = 0; c < 3; c++)
                                        res[c] -= Fi(o + c);
                            }
                        }
                    }
                };
                // reaction forces after a linear static solve: the linear ones (LinearEval); the heat flow of
                // conduction is linear in the temperatures already
                if (m.kind == 1)
                    LinearEval(s, 3, sum, eval);
                else
                    eval(sum);
                if (!ok)
                    return 0;
                if (m.kind == 1 && s->lin.on) {
                    // the linear solve left out the geometric stiffness of the thermal prestress at x0
                    // (MpMaterialStiffnessOnly), LinearEval differentiates the complete element loads: remove it
                    std::vector<ChVectorDynamic<>> geo;
                    MpGeometricLoads(s, ms, m.fel, geo);
                    for (size_t e = 0; e < m.fel.size() && e < geo.size(); e++) {
                        int nn = (int)m.fel[e]->GetNumNodes();
                        for (int k : m.loc[e]) {
                            int o = ms.tf ? nn + 3 * k : 3 * k;
                            if (o + 2 < geo[e].size())
                                for (int c = 0; c < 3; c++)
                                    sum[c] -= geo[e](o + c);
                        }
                    }
                }
                if (m.kind == 1 && ms.df) {
                    // External nodal loads on fixed monitored nodes are skipped by Chrono's residual assembly and
                    // carried directly by the support: equilibrium Fi + F_ext + F_grav + R = 0 gives
                    // R = -Fi - F_ext - F_grav (constant loads stay outside LinearEval).
                    std::set<ChNodeFEAbase*> fixed_seen;
                    for (size_t e = 0; e < m.fel.size(); e++) {
                        for (int k : m.loc[e]) {
                            auto nd = m.fel[e]->GetNode((unsigned int)k);
                            auto& ndata = ms.df->NodeData(nd);
                            if (!ndata.IsFixed())
                                continue;
                            if (fixed_seen.insert(nd.get()).second) {
                                ChVector3d fl = ndata.GetLoad();
                                sum[0] -= fl.x();
                                sum[1] -= fl.y();
                                sum[2] -= fl.z();
                            }
                        }
                    }
                    // Automatic gravity on fixed monitored nodes is skipped by LoadAutomaticGravity and carried
                    // directly by the support.
                    bool has_grav = false;
                    double rho = 0.0;
                    if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
                        has_grav = md->GetAutomaticGravity();
                        if (md->material)
                            rho = md->material->GetDensity();
                    } else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
                        has_grav = mt->GetAutomaticGravity();
                        if (mt->material_thermalstress)
                            rho = mt->material_thermalstress->GetDensity();
                    }
                    ChVector3d G = s->sys.GetGravitationalAcceleration();
                    if (has_grav && rho > 0.0 && G.Length2() > 0.0 && !fixed_seen.empty()) {
                        auto loadable = chrono_types::make_shared<ChFieldElementLoadableVolume>(nullptr, ms.df);
                        ChLoaderGravity grav_loader(nullptr, rho);
                        grav_loader.SetGravitationalAcceleration(G);
                        grav_loader.SetNumIntPoints(1);
                        grav_loader.SetLoadable(loadable);
                        for (size_t e = 0; e < m.fel.size(); e++) {
                            auto vol = std::dynamic_pointer_cast<ChFieldElementVolume>(m.fel[e]);
                            if (!vol)
                                continue;
                            bool any_fixed = false;
                            for (int k : m.loc[e]) {
                                if (fixed_seen.count(vol->GetNode((unsigned int)k).get())) {
                                    any_fixed = true;
                                    break;
                                }
                            }
                            if (!any_fixed)
                                continue;
                            loadable->SetElement(vol);
                            grav_loader.ComputeQ(nullptr, nullptr);
                            for (int k : m.loc[e]) {
                                if (!fixed_seen.count(vol->GetNode((unsigned int)k).get()))
                                    continue;
                                int o = 3 * k;
                                if (o + 2 < grav_loader.Q.size()) {
                                    sum[0] -= grav_loader.Q(o);
                                    sum[1] -= grav_loader.Q(o + 1);
                                    sum[2] -= grav_loader.Q(o + 2);
                                }
                            }
                        }
                    }
                }
                int nv = m.kind == 0 ? 1 : 3;
                if (max < nv)
                    return 0;
                for (int c = 0; c < nv; c++)
                    out[c] = sum[c];
                return nv;
            }
            case 2: {
                if (max < 3)
                    return 0;
                // reaction force (sum over the fixed nodes of minus the element forces on them) and,
                // for rotational nodes, the reaction moment about the centroid of the fixed nodes
                std::map<ChNodeFEAbase*, ChVector3d> pts;  // the distinct monitored nodes and their positions
                std::map<ChNodeFEAbase*, bool> pt_grav;    // true when attached mesh applies automatic gravity
                bool rot = false;
                for (size_t e = 0; e < m.el.size(); e++) {
                    auto& el = m.el[e];
                    bool has_grav = e < m.el_mesh.size() && m.el_mesh[e] && m.el_mesh[e]->GetAutomaticGravity();
                    unsigned int total = 0;
                    std::vector<unsigned int> off(el->GetNumNodes() + 1, 0);
                    for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                        off[k + 1] = off[k] + el->GetNodeNumCoordsPosLevel(k);
                    total = off.back();
                    for (int k : m.loc[e]) {
                        if (off[k] + 2 >= total)
                            continue;
                        auto node = el->GetNode(k);
                        ChVector3d p = VNULL;
                        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(node)) {
                            p = nr->GetPos();
                            if (off[k + 1] - off[k] >= 6 && off[k] + 5 < total)
                                rot = true;
                        } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(node)) {
                            p = nx->GetPos();
                        }
                        pts[node.get()] = p;
                        if (has_grav)
                            pt_grav[node.get()] = true;
                    }
                }
                ChVector3d c(0, 0, 0);
                for (auto& q : pts)
                    c += q.second;
                if (!pts.empty())
                    c /= (double)pts.size();
                // element forces on the monitored nodes: F = -sum f, M = -sum (node torque + (p - c) x f)
                auto eval = [&](double* res) {
                    ChVector3d F(0, 0, 0), M(0, 0, 0);
                    ChVectorDynamic<> Fi;
                    for (size_t e = 0; e < m.el.size(); e++) {
                        auto& el = m.el[e];
                        Fi.setZero(el->GetNumCoordsPosLevel());
                        el->ComputeInternalForces(Fi);
                        // offset of every node in the element vector
                        std::vector<unsigned int> off(el->GetNumNodes() + 1, 0);
                        for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                            off[k + 1] = off[k] + el->GetNodeNumCoordsPosLevel(k);
                        for (int k : m.loc[e]) {
                            int o = (int)off[k];
                            if (o + 2 >= Fi.size())
                                continue;
                            ChVector3d f = -ChVector3d(Fi(o), Fi(o + 1), Fi(o + 2));
                            ChVector3d tq = VNULL;
                            ChVector3d p = VNULL;
                            auto node = el->GetNode(k);
                            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(node)) {
                                p = nr->GetPos();
                                if (off[k + 1] - off[k] >= 6 && o + 5 < Fi.size())
                                    // element torques on xyzrot nodes are in the node frame
                                    tq = -nr->GetRot().Rotate(ChVector3d(Fi(o + 3), Fi(o + 4), Fi(o + 5)));
                            } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(node)) {
                                p = nx->GetPos();
                            }
                            F += f;
                            M += tq + Vcross(p - c, f);
                        }
                    }
                    res[0] = F.x();
                    res[1] = F.y();
                    res[2] = F.z();
                    res[3] = M.x();
                    res[4] = M.y();
                    res[5] = M.z();
                };
                double v6[6];
                LinearEval(s, 6, v6, eval);  // after a linear static solve the linear reactions
                ChVector3d F(v6[0], v6[1], v6[2]), M(v6[3], v6[4], v6[5]);
                // external forces applied on the fixed nodes go directly into the support (constant: not
                // part of the linearization)
                for (auto& q : pts) {
                    ChVector3d f = VNULL;
                    if (auto nr = dynamic_cast<ChNodeFEAxyzrot*>(q.first))
                        f = nr->GetForce();
                    else if (auto nx = dynamic_cast<ChNodeFEAxyz*>(q.first))
                        f = nx->GetForce();
                    if (f.Length2() > 0) {
                        F -= f;
                        M += Vcross(q.second - c, -f);
                    }
                }
                // gravity forces on fixed FE nodes are skipped by Chrono's residual assembly and carried
                // directly by the support (both element-distributed and lumped nodal mass contributions)
                if (s->sys.IsInitialized()) {
                    ChVector3d G = s->sys.GetGravitationalAcceleration();
                    if (G.Length2() > 0) {
                        ChVectorDynamic<> Fg;
                        for (size_t e = 0; e < m.el.size(); e++) {
                            if (e >= m.el_mesh.size() || !m.el_mesh[e] || !m.el_mesh[e]->GetAutomaticGravity())
                                continue;
                            auto& el = m.el[e];
                            std::vector<unsigned int> off(el->GetNumNodes() + 1, 0);
                            for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                                off[k + 1] = off[k] + el->GetNodeNumCoordsPosLevel(k);
                            bool any_fixed = false;
                            for (int k : m.loc[e]) {
                                if (off[k] + 2 < off.back() && el->GetNode(k)->IsFixed()) {
                                    any_fixed = true;
                                    break;
                                }
                            }
                            if (!any_fixed)
                                continue;
                            Fg.setZero(el->GetNumCoordsPosLevel());
                            el->ComputeGravityForces(Fg, G);
                            for (int k : m.loc[e]) {
                                int o = (int)off[k];
                                if (o + 2 >= Fg.size())
                                    continue;
                                auto node = el->GetNode(k);
                                if (!node->IsFixed())
                                    continue;
                                ChVector3d fg(Fg(o), Fg(o + 1), Fg(o + 2));
                                ChVector3d p = pts[node.get()];
                                F -= fg;
                                M += Vcross(p - c, -fg);
                                if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(node)) {
                                    if (off[k + 1] - off[k] >= 6 && o + 5 < Fg.size())
                                        M -= nr->GetRot().Rotate(ChVector3d(Fg(o + 3), Fg(o + 4), Fg(o + 5)));
                                }
                            }
                        }
                        for (auto& q : pts) {
                            if (!q.first->IsFixed() || !pt_grav[q.first])
                                continue;
                            double nm = 0;
                            if (auto nr = dynamic_cast<ChNodeFEAxyzrot*>(q.first))
                                nm = nr->GetMass();
                            else if (auto nx = dynamic_cast<ChNodeFEAxyz*>(q.first))
                                nm = nx->GetMass();
                            if (nm != 0) {
                                ChVector3d fg = nm * G;
                                F -= fg;
                                M += Vcross(q.second - c, -fg);
                            }
                        }
                    }
                }
                out[0] = F.x();
                out[1] = F.y();
                out[2] = F.z();
                if (max < 6 || !rot)
                    return 3;
                out[3] = M.x();
                out[4] = M.y();
                out[5] = M.z();
                return 6;
            }
            case 3: {
                auto sh = s->Shaft(m.solid);
                double tq = 0;  // torque of the couplings on the shaft
                for (auto& it : s->items) {
                    if (it.kind != ItemKind::ShaftCouple)
                        continue;
                    if (it.subtype == 0 && it.sa && it.sb) {
                        double T = it.k * (it.sa->GetPos() - it.sb->GetPos() - it.phase) + it.c * (it.sa->GetPosDt() - it.sb->GetPosDt());
                        if (it.sa == sh)
                            tq -= T;
                        if (it.sb == sh)
                            tq += T;
                    } else if (auto pl = std::dynamic_pointer_cast<ChShaftsPlanetary>(it.obj)) {
                        if (pl->GetShaft1() == sh.get())
                            tq += pl->GetReaction1();
                        if (pl->GetShaft2() == sh.get())
                            tq += pl->GetReaction2();
                        if (pl->GetShaft3() == sh.get())
                            tq += pl->GetTorqueReactionOn3();
                    } else if (auto c = std::dynamic_pointer_cast<ChShaftsCouple>(it.obj)) {
                        if (c->GetShaft1() == sh.get())
                            tq += c->GetReaction1();
                        if (c->GetShaft2() == sh.get())
                            tq += c->GetReaction2();
                    }
                }
                out[0] = -tq;  // ground on the system
                return 1;
            }
        }
    } catch (...) {
    }
    return 0;
}

int omp_initialize(OmpSys* s) {
    OMP_TRY
    s->lin.on = false;
    s->VehicleSync(s->sys.GetChTime());
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    // Springs and dampers load their Jacobians only when flagged stiff. Always stiffen on FE systems
    // and second-order implicit integrators (HHT, Newmark, Trapezoidal) when using a KRM-capable solver;
    // first-order EulerImplicitLinearized on rigid bodies stiffens per-spring in omp_step only when
    // omega*h > 0.25 or c*h/m > 0.25 so non-stiff oscillators retain zero-damping Symplectic Euler.
    if (s->solver_kind < OMP_SOLVER_BB || s->solver_kind > OMP_SOLVER_PSOR) {
        auto ts = s->sys.GetTimestepper();
        auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(ts);
        const bool second_order_imp = ts && (ts->GetType() == ChTimestepper::Type::HHT ||
                                             ts->GetType() == ChTimestepper::Type::NEWMARK ||
                                             ts->GetType() == ChTimestepper::Type::TRAPEZOIDAL ||
                                             ts->GetType() == ChTimestepper::Type::TRAPEZOIDAL_LINEARIZED);
        if (ti && (!s->meshes.empty() || second_order_imp))
            StiffenSprings(s);
    }
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    return 0;
    OMP_CATCH(-1)
}

int omp_state_save(OmpSys* s) {
    OMP_TRY
    if (!s->vehicles.empty() || !s->peris.empty() || !s->clouds.empty())
        throw std::runtime_error("vehicles, peridynamics and particle clouds cannot be saved and restored");
    if (s->sys.GetContactContainer()->GetNumContacts() > 0)
        throw std::runtime_error("the model has contacts, which the strong coupling does not save yet");
    // Fast direct binary in-memory checkpoint (ChState / ChStateDelta / reactions / ChCheckpointWriter
    // internal blocks): avoids ASCII formatting/parsing overhead across strong-FSI sub-iterations while
    // preserving bit-exact doubles, timestepper history, and FEA/plasticity internal state.
    s->sys.Setup();
    if (!s->sys.SupportsCheckpoint())
        throw std::runtime_error("system internal state cannot be checkpointed");
    auto ast = AdaptState(s);
    auto& fs = ast->fast_state;
    fs.np = s->sys.GetNumCoordsPosLevel();
    fs.nv = s->sys.GetNumCoordsVelLevel();
    fs.x.setZero(fs.np, &s->sys);
    fs.v.setZero(fs.nv, &s->sys);
    s->sys.StateGather(fs.x, fs.v, fs.time);
    fs.a.setZero(fs.nv, &s->sys);
    s->sys.StateGatherAcceleration(fs.a);
    ChVectorDynamic<> L(s->sys.GetNumConstraints());
    s->sys.StateGatherReactions(L);
    unsigned int cc_nc = s->sys.GetContactContainer() ? s->sys.GetContactContainer()->GetNumConstraints() : 0;
    unsigned int nc = s->sys.GetNumConstraints() >= cc_nc ? (s->sys.GetNumConstraints() - cc_nc) : 0;
    fs.L_saved = L.head(nc);
    ChCheckpointWriter internal;
    s->sys.SaveInternalState(internal);
    fs.internal_entries = internal.GetEntries();
    ChCheckpointWriter ts_writer;
    auto ts = s->sys.GetTimestepper();
    fs.ts_type = ts ? static_cast<int>(ts->GetType()) : -1;
    if (ts)
        ts->SaveInternalState(ts_writer);
    fs.ts_entries = ts_writer.GetEntries();
    fs.init_acc_done = ast->init_acc_done;
    fs.valid = true;
    s->state_saved = true;
    return 0;
    OMP_CATCH(-1)
}

static int RestoreStateImpl(OmpSys* s, bool preserve_solver_cache) {
    OMP_TRY
    if (!s->state_saved)
        throw std::runtime_error("no saved state");
    auto ast = AdaptState(s);
    if (ast && ast->fast_state.valid) {
        auto& fs = ast->fast_state;
        auto cc = s->sys.GetContactContainer();
        const bool had_contacts = cc && (cc->GetNumContacts() > 0 || cc->GetNumConstraints() > 0);
        const bool had_plastic_inc = ast->last_plastic_inc > 0.0;
        s->sys.Setup();
        if (s->sys.GetNumCoordsPosLevel() != fs.np || s->sys.GetNumCoordsVelLevel() != fs.nv)
            throw std::runtime_error("inconsistent number of states in binary checkpoint");
        unsigned int cc_nc = cc ? cc->GetNumConstraints() : 0;
        unsigned int nc = s->sys.GetNumConstraints() >= cc_nc ? (s->sys.GetNumConstraints() - cc_nc) : 0;
        if (static_cast<unsigned int>(fs.L_saved.size()) != nc)
            throw std::runtime_error("inconsistent number of constraints in binary checkpoint");
        auto ts = s->sys.GetTimestepper();
        if (ts && static_cast<int>(ts->GetType()) == fs.ts_type) {
            ChCheckpointReader ts_reader(fs.ts_entries);
            ts->LoadInternalState(ts_reader);
            ts_reader.CheckAtEnd();
        }
        s->sys.StateScatter(fs.x, fs.v, fs.time, UpdateFlags::UPDATE_ALL);
        s->sys.StateScatterAcceleration(fs.a);
        if (nc > 0 || s->sys.GetNumConstraints() > 0) {
            ChVectorDynamic<> L(s->sys.GetNumConstraints());
            s->sys.StateGatherReactions(L);
            L.head(fs.L_saved.size()) = fs.L_saved;
            s->sys.StateScatterReactions(L);
        }
        ChCheckpointReader internal_reader(fs.internal_entries);
        s->sys.LoadInternalState(internal_reader);
        internal_reader.CheckAtEnd();
        s->sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);
        s->sys.SetChTime(fs.time);
        ast->curr_max_peeq = CheckPlasticity(s) ? ComputeMaxPlasticStrain(s) : 0.0;
        ast->last_plastic_inc = 0.0;
        ast->init_acc_done = fs.init_acc_done;
        s->lin.on = false;
        if (!preserve_solver_cache || had_contacts) {
            // Full checkpoint reset (CoSim::reset_in_place) or a trial FSI sub-iteration that formed contacts:
            // wipe solver caches and force a fresh Jacobian on the next step for bit-exact repeatability and
            // clean contact-topology re-analysis.
            ast->last_jac_h = 0.0;
            ResetSolverCache(s);
        } else if (had_plastic_inc || ast->step_control || !HasReusableDirectFactor(s)) {
            // Same-step FSI rollback with fixed sparsity pattern, but the cached numeric tangent may reflect
            // trial plastic yielding, an internal step-size cut, or an invalid trial factorization: keep the
            // symbolic/equilibration cache (avoiding pattern re-learning and symbolic LU) while refreshing the
            // numeric Jacobian on the next step.
            ast->last_jac_h = 0.0;
        }
        // Otherwise (contact-free / zero-contact same-step FSI rollback with unchanged topology and valid factor):
        // preserve both the direct solver's symbolic/equilibration cache and ast->last_jac_h so modified Newton
        // (JacobianUpdate::AUTOMATIC) reuses the current-step tangent or performs a fast numeric SparseRefactor.
        return 0;
    }
    // Fallback to ASCII checkpoint if present
    ChCheckpointASCII cp(ChCheckpoint::Type::SYSTEM);
    std::istringstream is(s->state);
    cp.ReadStream(is);
    cp.Load(&s->sys);
    if (ast) {
        ast->last_jac_h = 0.0;
        ast->curr_max_peeq = CheckPlasticity(s) ? ComputeMaxPlasticStrain(s) : 0.0;
        ast->last_plastic_inc = 0.0;
    }
    s->lin.on = false;
    ResetSolverCache(s);
    return 0;
    OMP_CATCH(-1)
}

int omp_state_restore(OmpSys* s) {
    return RestoreStateImpl(s, false);
}

int omp_state_restore_fsi(OmpSys* s) {
    return RestoreStateImpl(s, true);
}

void omp_set_auto_jacobian(OmpSys* s, int enable) {
    if (!s)
        return;
    try {
        auto ast = AdaptState(s);
        ast->auto_jacobian = (enable != 0);
        ast->last_jac_h = 0.0;
        ApplyImplicitAdaptSettings(s, *ast);
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown error in omp_set_auto_jacobian";
    }
}

void omp_set_step_control(OmpSys* s, int enable) {
    if (!s)
        return;
    try {
        auto ast = AdaptState(s);
        ast->step_control = (enable != 0);
        ApplyImplicitAdaptSettings(s, *ast);
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown error in omp_set_step_control";
    }
}

void omp_set_sleeping(OmpSys* s, int enable, double min_speed, double min_wvel, double sleep_time) {
    if (!s)
        return;
    try {
        bool en = (enable != 0);
        s->sys.SetSleepingAllowed(en);
        for (auto& b : s->bodies) {
            if (!b || b->IsFixed())
                continue;
            b->SetSleepingAllowed(en);
            if (en) {
                if (min_speed > 0.0)
                    b->SetSleepMinLinVel(static_cast<float>(min_speed));
                if (min_wvel > 0.0)
                    b->SetSleepMinAngVel(static_cast<float>(min_wvel));
                if (sleep_time > 0.0)
                    b->SetSleepTime(static_cast<float>(sleep_time));
            } else if (b->IsSleeping()) {
                b->SetSleeping(false);
            }
        }
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown error in omp_set_sleeping";
    }
}

void omp_activity_probe(OmpSys* s, OmpActivity* out) {
    if (!out)
        return;
    out->n_contacts = 0;
    out->active_bodies = 0;
    out->max_v_contact_normal = 0.0;
    out->broadphase_min_toi = std::numeric_limits<double>::infinity();
    out->ke_bodies = 0.0;
    out->ke_fe = 0.0;
    out->max_plastic_inc = 0.0;
    out->has_fe = 0;
    out->fe_has_thermal = 0;
    if (!s)
        return;
    try {
        auto ast = AdaptState(s);
        out->n_contacts = static_cast<uint64_t>(s->sys.GetNumContacts());
        out->active_bodies = static_cast<uint64_t>(s->sys.GetNumBodiesActive());
        out->max_plastic_inc = ast ? ast->last_plastic_inc : 0.0;

        // 1. Active contact normal closing speed: max |(vA - vB) . n_c|
        if (out->n_contacts > 0) {
            if (auto cc = s->sys.GetContactContainer()) {
                auto cb = chrono_types::make_shared<OmpContactVelProbe>();
                cc->ReportAllContacts(cb);
                out->max_v_contact_normal = cb->max_vn;
            }
        }

        // 2. Rigid body & particle cloud kinetic energy [J]
        double ke_b = 0.0;
        for (auto& b : s->bodies) {
            if (!b || b->IsFixed() || b->IsSleeping())
                continue;
            ChVector3d v = b->GetPosDt();
            ChVector3d wl = b->GetAngVelLocal();
            ke_b += 0.5 * b->GetMass() * v.Length2() + 0.5 * wl.eigen().dot((b->GetInertia() * wl).eigen());
        }
        for (auto& c : s->clouds) {
            double m = c->GetMass();
            ChVector3d J = c->GetInertiaXX();
            for (unsigned int i = 0; i < c->GetNumParticles(); i++) {
                auto& p = c->Particle(i);
                auto wl = p.GetAngVelLocal();
                ke_b += 0.5 * m * p.GetPosDt().Length2() +
                        0.5 * (J.x() * wl.x() * wl.x() + J.y() * wl.y() * wl.y() + J.z() * wl.z() * wl.z());
            }
        }
        out->ke_bodies = ke_b;

        // 3. FEA flags and nodal kinetic energy [J]
        out->has_fe = (!s->meshes.empty() || !s->mp.empty()) ? 1 : 0;
        int fe_therm = 0;
        for (auto& ms : s->mp) {
            if (ms.mode == 0 || ms.mode == 1 || ms.tf != nullptr)
                fe_therm = 1;
        }
        for (auto& pt : s->parts) {
            if (pt.code == 47)
                fe_therm = 1;
        }
        out->fe_has_thermal = fe_therm;

        double ke_fe = 0.0;
        for (auto& ms : s->mp) {
            if (!ms.df)
                continue;
            for (auto& nd : ms.nodes) {
                const auto& d = ms.df->NodeData(nd);
                if (d.IsFixed())
                    continue;
                double m = d.GetLumpedMass();
                if (m <= 0.0)
                    m = 1e-3;
                ke_fe += 0.5 * m * d.GetPosDt().Length2();
            }
        }
        if (s->node_kinds.size() < s->nodes.size())
            s->SyncNodeKinds();
        for (size_t i = 0; i < s->nodes.size(); ++i) {
            auto& nd = s->nodes[i];
            switch (s->node_kinds[i]) {
                case omp::NodeKind::XyzRot: {
                    auto* nr = static_cast<ChNodeFEAxyzrot*>(nd.get());
                    if (nr->IsFixed())
                        break;
                    double m = nr->GetMass();
                    if (m <= 0.0)
                        m = 1e-3;
                    ChVector3d v = nr->GetPosDt();
                    ChVector3d wl = nr->GetAngVelLocal();
                    ke_fe += 0.5 * m * v.Length2() + 0.5 * wl.eigen().dot((nr->GetInertia() * wl).eigen());
                    if (nr->GetInertia().norm() <= 0.0)
                        ke_fe += 0.5 * 1e-6 * wl.Length2();
                    break;
                }
                case omp::NodeKind::Xyz: {
                    auto* nx = static_cast<ChNodeFEAxyz*>(nd.get());
                    if (nx->IsFixed())
                        break;
                    double m = nx->GetMass();
                    if (m <= 0.0)
                        m = 1e-3;
                    ke_fe += 0.5 * m * nx->GetPosDt().Length2();
                    break;
                }
                default:
                    break;
            }
        }
        out->ke_fe = ke_fe;

        // 4. Conservative broadphase AABB time-to-impact across colliding rigid bodies and FEA domains:
        //    t_TOI = min_{(A,B)} max(0, d_AABB(A,B)) / max(eps, (vA - vB) . d_hat + v_rot_A + v_rot_B).
        struct CollBox {
            ChAABB box;
            ChVector3d vel;
            double v_extra;
            bool fixed;
            std::shared_ptr<ChCollisionModel> cm;
        };
        std::vector<CollBox> cboxes;
        if (s->bodies.size() <= 256) {
            cboxes.reserve(s->bodies.size() + s->mp.size() + s->meshes.size());
            for (auto& b : s->bodies) {
                if (!b || !b->IsCollisionEnabled())
                    continue;
                ChAABB aabb = b->GetTotalAABB();
                auto cm = b->GetCollisionModel();
                if (aabb.IsInverted() && cm)
                    aabb = cm->GetBoundingBox(false);
                if (aabb.IsInverted())
                    continue;
                bool fx = b->IsFixed() || b->IsSleeping();
                ChVector3d v = fx ? VNULL : b->GetPosDt();
                double v_rot = fx ? 0.0 : b->GetAngVelParent().Length() * 0.5 * aabb.Size().Length();
                cboxes.push_back({aabb, v, v_rot, fx, cm});
            }
            for (size_t i = 0; i < s->mp.size(); ++i) {
                auto& ms = s->mp[i];
                if (!ms.df || ms.nodes.empty())
                    continue;
                ChAABB aabb;
                ChVector3d v_avg(0, 0, 0);
                for (auto& nd : ms.nodes) {
                    const auto& d = ms.df->NodeData(nd);
                    aabb += d.GetPos();
                    v_avg += d.GetPosDt();
                }
                v_avg *= (1.0 / static_cast<double>(ms.nodes.size()));
                double v_dev = 0.0;
                for (auto& nd : ms.nodes) {
                    const auto& d = ms.df->NodeData(nd);
                    v_dev = std::max(v_dev, (d.GetPosDt() - v_avg).Length());
                }
                double pad = 0.0;
                if (ast) {
                    auto it = ast->mp_contact_radius.find(static_cast<int>(i));
                    if (it != ast->mp_contact_radius.end())
                        pad = it->second;
                }
                if (pad > 0.0)
                    aabb = aabb.Inflate(ChVector3d(pad, pad, pad));
                if (!aabb.IsInverted())
                    cboxes.push_back({aabb, v_avg, v_dev, false, nullptr});
            }
            for (auto& mesh : s->meshes) {
                if (!mesh || mesh->GetNumContactSurfaces() == 0)
                    continue;
                ChAABB aabb;
                ChVector3d v_avg(0, 0, 0);
                size_t cnt = 0;
                for (auto& nd : mesh->GetNodes()) {
                    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nd)) {
                        aabb += nr->GetPos();
                        v_avg += nr->GetPosDt();
                        cnt++;
                    } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nd)) {
                        aabb += nx->GetPos();
                        v_avg += nx->GetPosDt();
                        cnt++;
                    }
                }
                if (cnt == 0 || aabb.IsInverted())
                    continue;
                v_avg *= (1.0 / static_cast<double>(cnt));
                double v_dev = 0.0;
                for (auto& nd : mesh->GetNodes()) {
                    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nd))
                        v_dev = std::max(v_dev, (nr->GetPosDt() - v_avg).Length());
                    else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nd))
                        v_dev = std::max(v_dev, (nx->GetPosDt() - v_avg).Length());
                }
                cboxes.push_back({aabb, v_avg, v_dev, false, nullptr});
            }
            double min_toi = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < cboxes.size(); ++i) {
                for (size_t j = i + 1; j < cboxes.size(); ++j) {
                    const auto& A = cboxes[i];
                    const auto& B = cboxes[j];
                    if (A.fixed && B.fixed)
                        continue;
                    if (A.cm && B.cm) {
                        if (!A.cm->CollidesWith(B.cm->GetFamily()) || !B.cm->CollidesWith(A.cm->GetFamily()))
                            continue;
                    }
                    ChVector3d sep(0, 0, 0);
                    for (int k = 0; k < 3; ++k) {
                        if (A.box.max[k] < B.box.min[k])
                            sep[k] = B.box.min[k] - A.box.max[k];
                        else if (B.box.max[k] < A.box.min[k])
                            sep[k] = -(A.box.min[k] - B.box.max[k]);
                    }
                    double dist = sep.Length();
                    if (dist <= 1e-12) {
                        ChVector3d cd = B.box.Center() - A.box.Center();
                        double cl = cd.Length();
                        double v_close =
                            (cl > 1e-12 ? (A.vel - B.vel).Dot(cd / cl) : (A.vel - B.vel).Length()) + A.v_extra +
                            B.v_extra;
                        if (v_close > 1e-9)
                            min_toi = 0.0;
                    } else {
                        ChVector3d d_hat = sep / dist;
                        double v_close = (A.vel - B.vel).Dot(d_hat) + A.v_extra + B.v_extra;
                        if (v_close > 1e-9)
                            min_toi = std::min(min_toi, dist / v_close);
                    }
                }
            }
            out->broadphase_min_toi = min_toi;
        }
    } catch (...) {
    }
}

int omp_can_hibernate_mech(OmpSys* s) {
    if (!s || s->multicore)
        return 0;
    try {
        // Disallow hibernation if any active multi-body/driven/coupled subsystem is present
        if (!s->vehicles.empty() || !s->peris.empty() || !s->clouds.empty() || !s->shafts.empty())
            return 0;
        if (!s->prestep.empty() || !s->loads_fn.empty() || !s->ext_force.empty() || !s->ext_torque.empty())
            return 0;
        if (s->loads && !s->loads->GetLoadList().empty())
            return 0;
        // Disallow thermal or thermo-elastic FEA (temperature field must keep advancing)
        for (auto& ms : s->mp) {
            if (ms.mode == 0 || ms.mode == 1 || ms.tf != nullptr)
                return 0;
        }
        for (auto& pt : s->parts) {
            if (pt.code == 47)
                return 0;
        }
        // Disallow conveyors or feeders in other physics items
        for (auto& it : s->sys.GetOtherPhysicsItems()) {
            if (std::dynamic_pointer_cast<ChConveyor>(it) || std::dynamic_pointer_cast<ChFeeder>(it))
                return 0;
        }
        // Inspect items: only passive joints / node links are allowed; non-prismatic/planar joints
        // require their attached bodies to be at rest so analytical linear coasting preserves constraints.
        auto body_moving = [](const ChBodyFrame* bf) -> bool {
            if (!bf)
                return false;
            if (auto* b = dynamic_cast<const ChBody*>(bf)) {
                if (b->IsFixed() || b->IsSleeping())
                    return false;
            }
            return bf->GetPosDt().Length2() > 1e-18 || bf->GetAngVelParent().Length2() > 1e-18;
        };
        auto body_rotating = [](const ChBodyFrame* bf) -> bool {
            if (!bf)
                return false;
            if (auto* b = dynamic_cast<const ChBody*>(bf)) {
                if (b->IsFixed() || b->IsSleeping())
                    return false;
            }
            return bf->GetAngVelParent().Length2() > 1e-18;
        };
        for (auto& it : s->items) {
            if (it.kind == ItemKind::NodeLink) {
                if (auto lnk = std::dynamic_pointer_cast<ChLink>(it.obj)) {
                    if (body_moving(lnk->GetBody1()) || body_moving(lnk->GetBody2()))
                        return 0;
                }
                continue;
            }
            if (it.kind != ItemKind::Joint)
                return 0;
            // Disallow imposed motion (21) and joints with unilateral limits (17, 18)
            if (it.subtype == 21 || it.subtype == 17 || it.subtype == 18)
                return 0;
            if (auto lnk = std::dynamic_pointer_cast<ChLink>(it.obj)) {
                if (it.subtype == 2 || it.subtype == 7) {
                    // Prismatic (2) / Planar (7): pure translational coasting preserves constraint when w == 0
                    if (body_rotating(lnk->GetBody1()) || body_rotating(lnk->GetBody2()))
                        return 0;
                } else {
                    // Revolute, spherical, universal, fixed, etc.: require attached bodies at rest
                    if (body_moving(lnk->GetBody1()) || body_moving(lnk->GetBody2()))
                        return 0;
                }
            } else if (it.obj) {
                // Non-ChLink joint (e.g. ChLinkDistance): disallow if any body is moving
                for (auto& b : s->bodies) {
                    if (b && !b->IsFixed() && !b->IsSleeping() &&
                        (b->GetPosDt().Length2() > 1e-18 || b->GetAngVelParent().Length2() > 1e-18))
                        return 0;
                }
            }
        }
        // Check gravity & per-body forces / torque-free nutation
        const bool has_grav = s->sys.GetGravitationalAcceleration().Length2() > 1e-16;
        if (has_grav) {
            for (auto& ms : s->mp) {
                if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
                    if (md->GetAutomaticGravity())
                        return 0;
                }
            }
            for (auto& mesh : s->meshes) {
                if (mesh && mesh->GetAutomaticGravity())
                    return 0;
            }
        }
        for (auto& b : s->bodies) {
            if (!b || b->IsFixed() || b->IsSleeping())
                continue;
            if (has_grav)
                return 0;
            if (!b->GetForces().empty())
                return 0;
            // Constant-omega coasting is only exact when gyroscopic torque w x (J*w) vanishes
            ChVector3d wl = b->GetAngVelLocal();
            if (wl.Length() > 1e-9) {
                ChVector3d Jw = b->GetInertia() * wl;
                if (Vcross(wl, Jw).Length() > 1e-9 * std::max(1.0, Jw.Length() * wl.Length()))
                    return 0;
            }
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

int omp_coast_step(OmpSys* s, double dt) {
    OMP_TRY
    if (!s || !(dt >= 0.0))
        throw std::runtime_error("invalid arguments to omp_coast_step");
    s->lin.on = false;
    double t_new = s->sys.GetChTime() + dt;
    s->sys.SetChTime(t_new);
    for (auto& b : s->bodies) {
        if (!b || b->IsFixed() || b->IsSleeping())
            continue;
        ChVector3d p = b->GetPos();
        ChVector3d v = b->GetPosDt();
        ChQuaterniond q = b->GetRot();
        ChVector3d w = b->GetAngVelParent();
        b->SetPos(p + v * dt);
        double w_mag = w.Length();
        if (w_mag * dt > 1e-12) {
            double half_theta = 0.5 * w_mag * dt;
            double s_ht = std::sin(half_theta) / w_mag;
            ChQuaterniond dq(std::cos(half_theta), w.x() * s_ht, w.y() * s_ht, w.z() * s_ht);
            q = (dq * q).GetNormalized();
            b->SetRot(q);
            b->SetAngVelParent(w);
        } else if (w_mag > 0.0) {
            ChQuaterniond dq(1.0, 0.5 * w.x() * dt, 0.5 * w.y() * dt, 0.5 * w.z() * dt);
            q = (dq * q).GetNormalized();
            b->SetRot(q);
            b->SetAngVelParent(w);
        }
        b->SetPosDt(v);
        b->SetPosDt2(VNULL);
        b->SetAngAccParent(VNULL);
        b->Update(t_new, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        b->SyncCollisionModels();
    }
    if (auto ast = AdaptState(s)) {
        ast->last_plastic_inc = 0.0;
    }
    return 0;
    OMP_CATCH(-1)
}

static bool HasFeThermalOrScalarField(const OmpSys* s) {
    for (const auto& ms : s->mp) {
        if (ms.mode == 0 || ms.mode == 1 || ms.tf != nullptr)
            return true;
    }
    for (const auto& pt : s->parts) {
        if (pt.code == 47)
            return true;
    }
    return false;
}

int omp_step(OmpSys* s, double h) {
    OMP_TRY
    s->lin.on = false;  // a step changes the state of a previous linear static solve
    // Chrono's EULER_IMPLICIT_LINEARIZED used to omit −h·(dF/dv)·v_old on its right-hand side, which
    // doubled every damping force with a supplied Jacobian; fixed at the root in the Chrono
    // submodule (ChTimestepperEulerImplicitLinearized::OnAdvance), so no per-component correction here.
    // vehicle subsystems (driver, terrain, tires, powertrain) are synchronized at the current
    // time and advanced before the multibody step, as in the Chrono::Vehicle demos
    PeriSetup(s);
    s->VehicleSync(s->sys.GetChTime());
    auto ast = AdaptState(s);
    if (ast && !ast->init_acc_done) {
        ast->init_acc_done = true;
        auto ts0 = s->sys.GetTimestepper();
        if (ts0 && (ts0->GetType() == ChTimestepper::Type::HHT || ts0->GetType() == ChTimestepper::Type::NEWMARK) &&
            !HasFeThermalOrScalarField(s) && s->vehicles.empty() && s->limits.empty()) {
            const double t0 = s->sys.GetChTime();
            s->ApplyTimeLoads(t0);
            WrapLimitSolver(s);
            SetViIterations(s);
            SyncSolverForStep(s, h);
            if (auto ti0 = std::dynamic_pointer_cast<ChTimestepperImplicit>(ts0); ti0 && s->meshes.empty())
                StiffenStiffSpringsForStep(s, h);
            s->InitializeSystem();
            auto exit_flag = s->sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION);
            if (exit_flag != AssemblyAnalysis::ExitFlag::SUCCESS) {
                ChStateDelta A_zero;
                A_zero.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
                s->sys.StateScatterAcceleration(A_zero);
                ChVectorDynamic<> L_zero = ChVectorDynamic<>::Zero(s->sys.GetNumConstraints());
                s->sys.StateScatterReactions(L_zero);
            }
            ResetSolverCache(s);
        }
    }
    s->ApplyTimeLoads(s->sys.GetChTime() + h);
    s->VehicleAdvance(h);
    WrapLimitSolver(s);
    SetViIterations(s);
    SyncSolverForStep(s, h);
    // (the return value of DoStepDynamics is always true: Newton solves that hit the iteration limit
    // are counted by the implicit timestepper instead)
    auto ts = s->sys.GetTimestepper();
    auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(ts);
    if (ti && s->meshes.empty() && ast && ast->total_steps == 0)
        StiffenStiffSpringsForStep(s, h);
    const bool multi_iter = ti && IsMultiIterImplicit(ts);
    bool forced_jac_refresh = false;
    if (ast && ast->auto_jacobian && multi_iter &&
        (ast->last_jac_h <= 0.0 || std::abs(h - ast->last_jac_h) > 0.02 * ast->last_jac_h)) {
        // ChTimestepperImplicit::OnAdvance does not auto-invalidate the factored tangent matrix
        // when the caller changes dt or restores a checkpoint (omp_state_restore resets last_jac_h = 0);
        // temporarily switch to EVERY_STEP for this step only so step 0 after restore computes a
        // fresh t = 0 Jacobian (bit-exact repeatability under CoSim::reset_in_place).
        ti->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::EVERY_STEP);
        forced_jac_refresh = true;
    }
    struct JacRestoreGuard {
        std::shared_ptr<ChTimestepperImplicit> ti;
        bool active;
        ~JacRestoreGuard() {
            if (active && ti)
                ti->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
        }
    } jac_guard{ti, forced_jac_refresh};

    const double peeq_before = ast ? ast->curr_max_peeq : 0.0;
    s->step_dt = h;
    s->sys.DoStepDynamics(h);
    if (forced_jac_refresh) {
        ti->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
        jac_guard.active = false;
    }
    if (ast) {
        ast->total_steps++;
        unsigned int step_setups = ti ? ti->GetNumStepSetupCalls() : s->sys.GetSolverSetupCount();
        ast->total_factorizations += step_setups;
        if (step_setups > 0 || ast->last_jac_h <= 0.0)
            ast->last_jac_h = h;
        if (CheckPlasticity(s)) {
            double peeq_after = ComputeMaxPlasticStrain(s);
            ast->last_plastic_inc = std::abs(peeq_after - peeq_before);
            ast->curr_max_peeq = peeq_after;
        } else {
            ast->last_plastic_inc = 0.0;
            ast->curr_max_peeq = 0.0;
        }
    }
    CheckFreeMotionIfRefused(s);
    // cumulative number of Newton solves accepted without convergence (0 for the other integrators)
    unsigned int terminated = 0;
    if (ti)
        terminated = ti->GetNumTerminated();
    return (int)std::min<unsigned int>(terminated, 1000000000u);
    OMP_CATCH(-1)
}

double omp_time(OmpSys* s) {
    if (!s)
        return 0.0;
    return omp_guarded(s, 0.0, [&]() -> double { return s->sys.GetChTime(); });
}

int omp_num_coords(OmpSys* s, int* npos, int* nvel, int* ncon) {
    OMP_TRY
    s->InitializeSystem();
    s->sys.Setup();
    *npos = (int)s->sys.GetNumCoordsPosLevel();
    *nvel = (int)s->sys.GetNumCoordsVelLevel();
    *ncon = (int)s->sys.GetNumConstraints();
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"

// ----------------------------------------------------------------- visual shapes export

// Triangulates the visual model of a body (Chrono visualization assets: triangle meshes,
// model files, boxes, cylinders, spheres, ellipsoids) in the body's reference frame.
static void BodyVisual(ChPhysicsItem* item, std::vector<ChVector3d>& V, std::vector<ChVector3i>& T, ChColor& color) {
    auto vm = item->GetVisualModel();
    if (!vm)
        return;
    bool have_color = false;
    for (auto& inst : vm->GetShapeInstances()) {
        auto& sh = inst.shape;
        if (!sh || !sh->IsVisible())
            continue;
        const ChFramed& f = inst.frame;
        int base = (int)V.size();
        auto add = [&](const ChVector3d& p) { V.push_back(f.TransformPointLocalToParent(p)); };
        if (auto tm = std::dynamic_pointer_cast<ChVisualShapeTriangleMesh>(sh)) {
            auto m = tm->GetMesh();
            if (!m)
                continue;
            ChVector3d sc = tm->GetScale();
            for (auto& v : m->GetCoordsVertices())
                add(ChVector3d(v.x() * sc.x(), v.y() * sc.y(), v.z() * sc.z()));
            for (auto& t : m->GetIndicesVertices())
                T.push_back(ChVector3i(base + t.x(), base + t.y(), base + t.z()));
        } else if (auto mf = std::dynamic_pointer_cast<ChVisualShapeModelFile>(sh)) {
            auto m = ChTriangleMeshConnected::CreateFromWavefrontFile(mf->GetFilename(), false, false);
            if (!m)
                continue;
            ChVector3d sc = mf->GetScale();
            for (auto& v : m->GetCoordsVertices())
                add(ChVector3d(v.x() * sc.x(), v.y() * sc.y(), v.z() * sc.z()));
            for (auto& t : m->GetIndicesVertices())
                T.push_back(ChVector3i(base + t.x(), base + t.y(), base + t.z()));
        } else if (auto bx = std::dynamic_pointer_cast<ChVisualShapeBox>(sh)) {
            ChVector3d h = bx->GetHalflengths();
            for (int i = 0; i < 8; i++)
                add(ChVector3d((i & 1 ? 1 : -1) * h.x(), (i & 2 ? 1 : -1) * h.y(), (i & 4 ? 1 : -1) * h.z()));
            int q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
            for (auto& r : q) {
                T.push_back(ChVector3i(base + r[0], base + r[1], base + r[2]));
                T.push_back(ChVector3i(base + r[0], base + r[2], base + r[3]));
            }
        } else if (auto cy = std::dynamic_pointer_cast<ChVisualShapeCylinder>(sh)) {
            double r = cy->GetRadius(), h = cy->GetHeight() / 2;
            const int n = 32;
            for (int i = 0; i < n; i++) {
                double a = CH_2PI * i / n;
                add(ChVector3d(r * std::cos(a), r * std::sin(a), -h));
                add(ChVector3d(r * std::cos(a), r * std::sin(a), h));
            }
            add(ChVector3d(0, 0, -h));
            add(ChVector3d(0, 0, h));
            for (int i = 0; i < n; i++) {
                int a0 = base + 2 * i, a1 = base + 2 * i + 1, b0 = base + 2 * ((i + 1) % n), b1 = b0 + 1;
                T.push_back(ChVector3i(a0, b0, b1));
                T.push_back(ChVector3i(a0, b1, a1));
                T.push_back(ChVector3i(base + 2 * n, b0, a0));
                T.push_back(ChVector3i(base + 2 * n + 1, a1, b1));
            }
        } else if (auto cap = std::dynamic_pointer_cast<ChVisualShapeCapsule>(sh)) {
            double r = cap->GetRadius(), hh = cap->GetHeight() / 2;
            const int nu = 24, nh = 6;
            // latitude rings from north pole (+Z) to equator (+hh), then equator (-hh) to south pole (-Z)
            const int nrings = 2 * nh + 1;
            for (int j = 0; j <= nrings; j++) {
                double ph, zoff;
                if (j <= nh) {
                    ph = (CH_PI_2 * j) / nh;
                    zoff = hh;
                } else {
                    ph = CH_PI_2 + (CH_PI_2 * (j - nh - 1)) / nh;
                    zoff = -hh;
                }
                double sr = r * std::sin(ph), cz = zoff + r * std::cos(ph);
                for (int i = 0; i <= nu; i++) {
                    double th = CH_2PI * i / nu;
                    add(ChVector3d(sr * std::cos(th), sr * std::sin(th), cz));
                }
            }
            for (int j = 0; j < nrings; j++)
                for (int i = 0; i < nu; i++) {
                    int a = base + j * (nu + 1) + i, b = a + nu + 1;
                    T.push_back(ChVector3i(a, b, b + 1));
                    T.push_back(ChVector3i(a, b + 1, a + 1));
                }
        } else if (auto cn = std::dynamic_pointer_cast<ChVisualShapeCone>(sh)) {
            double r = cn->GetRadius(), hh = cn->GetHeight() / 2;
            const int n = 32;
            for (int i = 0; i < n; i++) {
                double a = CH_2PI * i / n;
                add(ChVector3d(r * std::cos(a), r * std::sin(a), -hh));
            }
            int apex = base + n;
            int bctr = base + n + 1;
            add(ChVector3d(0, 0, hh));
            add(ChVector3d(0, 0, -hh));
            for (int i = 0; i < n; i++) {
                int a0 = base + i, b0 = base + ((i + 1) % n);
                T.push_back(ChVector3i(a0, b0, apex));
                T.push_back(ChVector3i(bctr, b0, a0));
            }
        } else if (auto sp = std::dynamic_pointer_cast<ChVisualShapeSphere>(sh)) {
            double r = sp->GetRadius();
            ChVector3d ax(r, r, r);
            const int nu = 24, nv = 12;
            for (int j = 0; j <= nv; j++)
                for (int i = 0; i <= nu; i++) {
                    double th = CH_2PI * i / nu, ph = CH_PI * j / nv;
                    add(ChVector3d(ax.x() * std::sin(ph) * std::cos(th), ax.y() * std::sin(ph) * std::sin(th), ax.z() * std::cos(ph)));
                }
            for (int j = 0; j < nv; j++)
                for (int i = 0; i < nu; i++) {
                    int a = base + j * (nu + 1) + i, b = a + nu + 1;
                    T.push_back(ChVector3i(a, b, b + 1));
                    T.push_back(ChVector3i(a, b + 1, a + 1));
                }
        } else if (auto el = std::dynamic_pointer_cast<ChVisualShapeEllipsoid>(sh)) {
            ChVector3d ax = el->GetSemiaxes();
            const int nu = 24, nv = 12;
            for (int j = 0; j <= nv; j++)
                for (int i = 0; i <= nu; i++) {
                    double th = CH_2PI * i / nu, ph = CH_PI * j / nv;
                    add(ChVector3d(ax.x() * std::sin(ph) * std::cos(th), ax.y() * std::sin(ph) * std::sin(th), ax.z() * std::cos(ph)));
                }
            for (int j = 0; j < nv; j++)
                for (int i = 0; i < nu; i++) {
                    int a = base + j * (nu + 1) + i, b = a + nu + 1;
                    T.push_back(ChVector3i(a, b, b + 1));
                    T.push_back(ChVector3i(a, b + 1, a + 1));
                }
        } else {
            continue;
        }
        if (!have_color) {
            color = sh->GetColor();
            have_color = true;
        }
    }
}

extern "C" {

int omp_body_visual(OmpSys* s, int body, double* verts, int maxv, int* tris, int maxt, float rgb[3], int* nv, int* nt) {
    OMP_TRY
    auto b = s->Body(body);
    std::vector<ChVector3d> V;
    std::vector<ChVector3i> T;
    ChColor c(0.6f, 0.6f, 0.6f);
    BodyVisual(b.get(), V, T, c);
    *nv = (int)V.size();
    *nt = (int)T.size();
    if (rgb) {
        rgb[0] = c.R;
        rgb[1] = c.G;
        rgb[2] = c.B;
    }
    if (verts)
        for (int i = 0; i < std::min(*nv, maxv); i++)
            for (int k = 0; k < 3; k++)
                verts[3 * i + k] = V[i][k];
    if (tris)
        for (int i = 0; i < std::min(*nt, maxt); i++)
            for (int k = 0; k < 3; k++)
                tris[3 * i + k] = T[i][k];
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"
