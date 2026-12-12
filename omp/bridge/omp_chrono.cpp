// =============================================================================
// omp_chrono — implementation of the flat C API over Project Chrono.
// See omp_chrono.h for the contract. Everything here creates and drives genuine
// Chrono objects; no physics is implemented in this file.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

#include <Eigen/SVD>
#include <Eigen/QR>
#include <Eigen/SparseQR>
#include <Eigen/OrderingMethods>
#include "chrono/ChVersion.h"
#include "chrono/core/ChDataPath.h"
#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono/physics/ChContactMaterialNSC.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkLockGear.h"
#include "chrono/physics/ChLinkLockPulley.h"
#include "chrono/physics/ChLinkLockScrew.h"
#include "chrono/physics/ChLinkUniversal.h"
#include "chrono/physics/ChLinkDistance.h"
#include "chrono/physics/ChLinkRevoluteSpherical.h"
#include "chrono/physics/ChLinkRevoluteTranslational.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChLinkRSDA.h"
#include "chrono/physics/ChLinkMotionImposed.h"
#include "chrono/physics/ChLinkMotorRotationAngle.h"
#include "chrono/physics/ChLinkMotorRotationSpeed.h"
#include "chrono/physics/ChLinkMotorRotationTorque.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"
#include "chrono/physics/ChLinkMotorLinearSpeed.h"
#include "chrono/physics/ChLinkMotorLinearForce.h"
#include "chrono/physics/ChLoadsBody.h"
#include "chrono/physics/ChHydraulicActuator.h"
#include "chrono/physics/ChConveyor.h"
#include "chrono/physics/ChShaftsTorsionSpring.h"
#include "chrono/physics/ChShaftsLoads.h"
#include "chrono/physics/ChShaftsGear.h"
#include "chrono/physics/ChShaftsGearbox.h"
#include "chrono/physics/ChShaftsGearboxAngled.h"
#include "chrono/physics/ChShaftsClutch.h"
#include "chrono/physics/ChShaftsFreewheel.h"
#include "chrono/physics/ChShaftsAppliedTorque.h"
#include "chrono/physics/ChShaftsMotorSpeed.h"
#include "chrono/physics/ChShaftsMotorPosition.h"
#include "chrono/physics/ChShaftsMotorLoad.h"
#include "chrono/physics/ChShaftsThermalEngine.h"
#include "chrono/physics/ChShaftsPlanetary.h"
#include "chrono/physics/ChShaftsTorqueConverter.h"
#include "chrono/physics/ChShaftBodyConstraint.h"
#include "chrono/functions/ChFunctionPositionXYZFunctions.h"
#include "chrono/functions/ChFunctionRotationAxis.h"
#include "chrono/geometry/ChLineBSpline.h"
#include "chrono/input_output/ChCheckpointASCII.h"
#include "chrono/input_output/ChCheckpointBlock.h"
#ifdef OMP_HAVE_PARDISOMKL
#include "chrono_pardisomkl/ChSolverPardisoMKL.h"
#endif
#ifdef OMP_HAVE_MUMPS
#include "chrono_mumps/ChSolverMumps.h"
#endif
#include "chrono/physics/ChLinkLockBrake.h"
#include "chrono/physics/ChLinkLockClearance.h"
#include "chrono/physics/ChLinkLockLinActuator.h"
#include "chrono/physics/ChLinkLockPointSpline.h"
#include "chrono/physics/ChLinkLockTrajectory.h"
#include "chrono/physics/ChLinkMotorRotationDriveline.h"
#include "chrono/physics/ChLinkMotorLinearDriveline.h"
#include "chrono/physics/ChFeeder.h"
#include "chrono/physics/ChParticleCloud.h"
#include "chrono/physics/ChLoadHydrodynamics.h"
#include "chrono/physics/ChShaftsGear.h"
#include "chrono/collision/ChCollisionShapeSphere.h"
#include "chrono/collision/ChCollisionShapeCapsule.h"
#include "chrono/collision/ChCollisionShapeCone.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/assets/ChVisualModel.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/assets/ChVisualShapeModelFile.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeCapsule.h"
#include "chrono/assets/ChVisualShapeCone.h"
#include "chrono/assets/ChVisualShapeSphere.h"
#include "chrono/assets/ChVisualShapeEllipsoid.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChDirectSolverLScomplex.h"
#include "chrono/solver/ChIterativeSolver.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSolverPSOR.h"
#include "chrono/solver/ChSolverADMM.h"
#include "chrono/timestepper/ChTimestepper.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChElementBeamEuler.h"
#include "chrono/fea/ChElementBeamIGA.h"
#include "chrono/fea/ChElementBeamTaperedTimoshenko.h"
#include "chrono/fea/ChElementBeamTaperedTimoshenkoFPM.h"
#include "chrono/fea/ChElementBeamANCF_3243.h"
#include "chrono/fea/ChElementBeamANCF_3333.h"
#include "chrono/fea/ChElementCableANCF.h"
#include "chrono/fea/ChElementBar.h"
#include "chrono/fea/ChElementSpring.h"
#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChElementShellANCF_3443.h"
#include "chrono/fea/ChElementShellANCF_3833.h"
#include "chrono/fea/ChElementShellBST.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChElementTetraCorot_10.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChElementHexaCorot_20.h"
#include "chrono/fea/ChElementHexaANCF_3813.h"
#include "chrono/fea/ChElementHexaANCF_3813_9.h"
#include "chrono/fea/ChElementHexaANCF_3843.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChMaterialShellKirchhoff.h"
#include "chrono/fea/ChMaterialShellANCF.h"
#include "chrono/fea/ChMaterialBeamANCF.h"
#include "chrono/fea/ChMaterialHexaANCF.h"
#include "chrono/fea/ChBeamSectionEuler.h"
#include "chrono/fea/ChLinkBeamIGAFrame.h"
#include "chrono/fea/ChLinkNodeFace.h"
#include "chrono/fea/ChLinkNodeSlopeFrame.h"
#include "chrono/fea/ChBeamSectionCosserat.h"
#include "chrono/fea/ChBeamSectionTaperedTimoshenko.h"
#include "chrono/fea/ChBeamSectionTaperedTimoshenkoFPM.h"
#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChContinuumThermal.h"
#include "chrono/fea/ChContinuumElectrostatics.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/fea/ChNodeFEAxyzDD.h"
#include "chrono/fea/ChNodeFEAxyzDDD.h"
#include "chrono/fea/ChNodeFEAxyzP.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/ChNodeFEAcurv.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChLinkNodeNode.h"
#include "chrono/fea/ChContactSurfaceMesh.h"
#include <thread>
#include <Eigen/SparseLU>
#ifdef OMP_HAVE_MULTICORE
    #include "chrono_multicore/physics/ChSystemMulticore.h"
#endif
#include "chrono/fea/ChContactSurfaceSegmentSet.h"
#include "chrono/fea/ChContactSurfaceNodeCloud.h"

#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4Face.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8Face.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableSurface.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChLoaderHeatFlux.h"
#include "chrono/fea/multiphysics/ChLoaderHeatConvection.h"
#include "chrono/fea/multiphysics/ChLoaderHeatRadiation.h"
#include "chrono/fea/multiphysics/ChLoaderHeatVolumetricSource.h"
#include "chrono/fea/multiphysics/ChLinkFieldNode.h"

#include "chrono/physics/ChModalAnalysisUndamped.h"
#include "chrono/physics/ChBucklingAnalysis.h"
#include "chrono/timestepper/ChStaticArcLengthAnalysis.h"
#include "chrono/physics/ChModalAnalysisDamped.h"
#include "chrono_modal/ChCmsDamping.h"
#include "chrono/solver/ChGeneralizedEigenSolverSym.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"
#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/solver/ChSystemDescriptor.h"

#include <Eigen/Eigenvalues>  // after the Chrono headers (Chrono installs an Eigen plugin)

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;
using namespace omp;

namespace {

ChVector3d V(const double* p) {
    return ChVector3d(p[0], p[1], p[2]);
}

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

// Collision envelope / safe margin given by the study (omp_set_collision_envelope; > 0 applies to every body as given).
// Otherwise (0 = automatic) each body gets a safe margin and, with NSC contact, an envelope relative to its size.
thread_local bool g_user_envelope = false;
thread_local bool g_user_margin = false;

// Smallest side of the axis-aligned bounding box of a set of points.
double BoxExtentMin(const std::vector<ChVector3d>& v) {
    if (v.empty())
        return 0;
    ChVector3d lo = v[0], hi = v[0];
    for (auto& q : v)
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min(lo[k], q[k]);
            hi[k] = std::max(hi[k], q[k]);
        }
    return std::min(hi.x() - lo.x(), std::min(hi.y() - lo.y(), hi.z() - lo.z()));
}

// Number of equal collision segments of a long shape. With single-precision Bullet, GJK loses accuracy when a convex
// shape is much longer than the contact region (penetration errors of several % at length / radius 8 and more), and
// such shapes can be collided as a compound of abutting segments with length / thickness <= 2. Chrono is built with
// double-precision Bullet here (CH_USE_BULLET_DOUBLE), which resolves slender shapes exactly, and the segments are
// not free: a ball rolling along a segmented cylinder feels the seams (height changes of 7e-5 m, speed losses of
// 1 - 3 %). So shapes are kept whole unless OMP_SPLIT_SLENDER_SHAPES is defined (for a single-precision Chrono).
int SplitCount(double length, double thickness) {
#ifdef OMP_SPLIT_SLENDER_SHAPES
    if (!(thickness > 0) || length / thickness <= 4.0)
        return 1;
    return (int)std::min(256.0, std::ceil(length / (2.0 * thickness)));
#else
    (void)length;
    (void)thickness;
    return 1;
#endif
}

// Automatic collision margin and envelope of a body from its smallest half dimension `hmin` [m], set on its collision
// model before the shapes are populated (when the body is added to the system): the rounding of GJK shapes (convex
// hull, cylinder, rounded shapes) by the safe margin takes away that much of the supported footprint, so the margin is
// 2 % of the half dimension (at most the default of 0.01 m, at least 1e-4 m). With NSC contact the envelope only sets how
// early contacts are created (it no longer inflates the shapes): half the half dimension, at most the default 0.03 m,
// at least 1 mm, so that small particles do not pair up 3 cm away.
void AutoCollisionSize(OmpSys* s, ChBody& b, double hmin) {
    if (s->multicore || !(hmin > 0))
        return;
    auto cm = b.GetCollisionModel();
    if (!cm)
        return;
    if (!g_user_margin)
        cm->SetSafeMargin((float)std::min((double)cm->GetSafeMargin(), std::max(0.02 * hmin, 1e-4)));
    if (s->nsc && !g_user_envelope)
        cm->SetEnvelope((float)std::min((double)cm->GetEnvelope(), std::max(0.5 * hmin, 1e-3)));
}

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
      multicore(use_multicore) {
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

// Bodies that cannot move (fixed, or welded to a fixed body through a chain of fixed joints and fully
// fixed supports) are kept from colliding with each other: Chrono skips a contact only when both bodies
// are fixed, so overlapping immobile parts (bin walls meeting at a corner, a dome welded onto the floor)
// produced large contact forces that act on nothing. They go into collision family 14, the family of
// Chrono::Vehicle's rigid terrain, which does not collide with itself either; mobile bodies still collide
// with them. Bodies already in another family (vehicle subsystems, terrain) are left as they are.
static void SeparateImmobileBodies(ChSystem& sys) {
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
        auto mate = std::dynamic_pointer_cast<ChLinkMateGeneric>(l);
        if (!mate || !mate->IsActive() || !mate->IsConstrainedX() || !mate->IsConstrainedY() || !mate->IsConstrainedZ() ||
            !mate->IsConstrainedRx() || !mate->IsConstrainedRy() || !mate->IsConstrainedRz())
            continue;
        auto* b1 = dynamic_cast<ChBody*>(mate->GetBody1());
        auto* b2 = dynamic_cast<ChBody*>(mate->GetBody2());
        if (b1 && b2)
            parent[find(b1)] = find(b2);
    }
    std::set<ChBody*> fixed_roots;
    for (auto& b : sys.GetBodies())
        if (b->IsFixed())
            fixed_roots.insert(find(b.get()));
    for (auto& b : sys.GetBodies()) {
        if (!fixed_roots.count(find(b.get())))
            continue;
        auto model = b->GetCollisionModel();
        if (!model || model->GetFamily() != 0)
            continue;
        model->SetFamily(kImmobileFamily);
        model->DisallowCollisionsWith(kImmobileFamily);
    }
}

void OmpSys::InitializeSystem() {
    if (sys.IsInitialized())
        return;
    SeparateImmobileBodies(sys);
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

int OmpSys::AddBody(std::shared_ptr<ChBody> b) {
    sys.AddBody(b);
    bodies.push_back(b);
    return (int)bodies.size() - 1;
}

void OmpSys::ApplyTimeLoads(double t) {
    // nodal forces accumulate: reset every loaded node first
    for (int n : loaded_nodes) {
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nodes[n]))
            nr->SetForce(VNULL);
        else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nodes[n]))
            nx->SetForce(VNULL);
        else if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(nodes[n]))
            np->SetLoad(0);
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

namespace {

// Fast in-memory binary checkpoint (ChState / ChStateDelta / reactions / internal state blocks)
// replacing ASCII string serialization for strong-FSI sub-iterations.
struct OmpFastState {
    bool valid = false;
    double time = 0.0;
    unsigned int np = 0;
    unsigned int nv = 0;
    ChState x;
    ChStateDelta v;
    ChStateDelta a;
    ChVectorDynamic<double> L_saved;
    int ts_type = -1;
    std::vector<ChCheckpointEntry> internal_entries;
    std::vector<ChCheckpointEntry> ts_entries;
};

// Per-OmpSys adaptive-stepping, frozen-Jacobian, plasticity-tracking, and fast-checkpoint state.
// Stored outside OmpSys so omp_internal.h ABI remains unchanged for sibling bridge units.
struct OmpAdaptState {
    bool auto_jacobian = false;
    bool step_control = false;
    double last_jac_h = 0.0;
    uint64_t total_steps = 0;
    uint64_t total_factorizations = 0;
    double curr_max_peeq = 0.0;
    double last_plastic_inc = 0.0;
    std::map<int, double> mp_contact_radius;
    OmpFastState fast_state;
};

std::mutex g_adapt_mu;
std::unordered_map<const OmpSys*, std::shared_ptr<OmpAdaptState>> g_adapt;

std::shared_ptr<OmpAdaptState> AdaptState(const OmpSys* s) {
    if (!s)
        return nullptr;
    std::lock_guard<std::mutex> lk(g_adapt_mu);
    auto& ptr = g_adapt[s];
    if (!ptr)
        ptr = std::make_shared<OmpAdaptState>();
    return ptr;
}

void EraseAdaptState(const OmpSys* s) {
    if (!s)
        return;
    std::lock_guard<std::mutex> lk(g_adapt_mu);
    g_adapt.erase(s);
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

// Contact normal closing-speed probe across all active contacts: max |(vA - vB) . n_c|.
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

extern "C" {

OmpSys* omp_create(int nsc) {
    return omp_create_ex(nsc, 0, 0);
}

OmpSys* omp_create_ex(int nsc, int multicore, int threads) {
    try {
        auto* s = new OmpSys(nsc != 0, multicore != 0);
        // OpenMP threads of Chrono (FEA element loops, collision, Eigen); 0 = all cores
        int n = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency());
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
    return s->multicore ? 1 : 0;
}

void omp_set_cancel(OmpSys* s, const unsigned char* flag) {
    static_assert(sizeof(std::atomic<unsigned char>) == 1 && std::atomic<unsigned char>::is_always_lock_free, "atomic byte");
    s->cancel = reinterpret_cast<const std::atomic<unsigned char>*>(flag);
}

void omp_destroy(OmpSys* s) {
    EraseAdaptState(s);
    delete s;
}

const char* omp_last_error(const OmpSys* s) {
    return s ? s->err.c_str() : "null system";
}

const char* omp_chrono_version(void) {
    return CHRONO_VERSION;
}

void omp_set_gravity(OmpSys* s, const double g[3]) {
    s->sys.SetGravitationalAcceleration(V(g));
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
    try {
        return s->funcs[fn]->GetVal(t);
    } catch (const std::exception& e) {
        s->err = e.what();
        return 0.0;
    } catch (...) {
        s->err = "unknown error in omp_function_eval";
        return 0.0;
    }
}

double omp_function_der(OmpSys* s, int fn, double t) {
    if (!s || fn < 0 || fn >= (int)s->funcs.size())
        return 0.0;
    try {
        return s->funcs[fn]->GetDer(t);
    } catch (const std::exception& e) {
        s->err = e.what();
        return 0.0;
    } catch (...) {
        s->err = "unknown error in omp_function_der";
        return 0.0;
    }
}

void omp_function_set_const(OmpSys* s, int fn, double v) {
    if (fn < 0 || fn >= (int)s->funcs.size())
        return;
    if (auto c = std::dynamic_pointer_cast<ChFunctionConst>(s->funcs[fn]))
        c->SetConstant(v);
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
    if (fn < 0 || fn >= (int)s->funcs.size())
        return;
    if (auto live = std::dynamic_pointer_cast<OmpLiveFunction>(s->funcs[fn])) {
        live->override_on = (enable != 0);
        live->value = v;
        live->deriv = dv;
    }
}

// ---------------------------------------------------------------------------- bodies

int omp_body_add(OmpSys* s, int shape, const double dims[3], const double* pts, int npts, const char* path,
                 int mass_mode, double density, double mass, const double inertia[6], const double pos[3],
                 const double quat[4], const double vel[3], const double angvel[3], int fixed, int collide,
                 double friction, double restitution, double young, double rolling, double spinning) {
    OMP_TRY
    std::shared_ptr<ChContactMaterial> mat;
    if (collide)
        mat = s->Mat(friction, restitution, young, rolling, spinning);
    double rho = density > 0 ? density : 1000.0;
    bool col = collide != 0;
    std::shared_ptr<ChBody> b;
    double hmin = 0;  // smallest half dimension of the collision shapes (0: unknown), see AutoCollisionSize
    switch (shape) {
        case 0: {
            // a slender box that can meet curved shapes (omp_set_collision_split) collides as a compound of segments
            int la = dims[0] >= dims[1] && dims[0] >= dims[2] ? 0 : (dims[1] >= dims[2] ? 1 : 2);
            double thick = std::max(dims[(la + 1) % 3], dims[(la + 2) % 3]);
            int nseg = (col && s->split_boxes && !s->multicore) ? SplitCount(dims[la], thick) : 1;
            b = chrono_types::make_shared<ChBodyEasyBox>(dims[0], dims[1], dims[2], rho, true, col && nseg == 1, mat);
            ChVector3d sz(dims[0], dims[1], dims[2]);
            if (nseg > 1) {
                sz[la] = dims[la] / nseg;
                for (int k = 0; k < nseg; k++) {
                    ChVector3d off(0, 0, 0);
                    off[la] = -0.5 * dims[la] + (k + 0.5) * sz[la];
                    b->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeBox>(mat, sz), ChFrame<>(off, QUNIT));
                }
                b->EnableCollision(true);
            }
            hmin = 0.5 * std::min(sz.x(), std::min(sz.y(), sz.z()));
            break;
        }
        case 1:
            b = chrono_types::make_shared<ChBodyEasySphere>(dims[0], rho, true, col, mat);
            hmin = dims[0];
            break;
        case 2: {
            ChAxis ax = dims[2] < 0.5 ? ChAxis::X : (dims[2] < 1.5 ? ChAxis::Y : ChAxis::Z);
            int nseg = (col && !s->multicore) ? SplitCount(dims[1], 2.0 * dims[0]) : 1;
            b = chrono_types::make_shared<ChBodyEasyCylinder>(ax, dims[0], dims[1], rho, true, col && nseg == 1, mat);
            double hseg = dims[1] / nseg;
            if (nseg > 1) {
                // the collision cylinder of ChBodyEasyCylinder lies along Z, turned onto the requested axis
                ChQuaterniond rot = ax == ChAxis::X ? QuatFromAngleY(CH_PI_2) : (ax == ChAxis::Y ? QuatFromAngleX(CH_PI_2) : QUNIT);
                ChVector3d e = ax == ChAxis::X ? ChVector3d(1, 0, 0) : (ax == ChAxis::Y ? ChVector3d(0, 1, 0) : ChVector3d(0, 0, 1));
                for (int k = 0; k < nseg; k++) {
                    double off = -0.5 * dims[1] + (k + 0.5) * hseg;
                    b->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeCylinder>(mat, dims[0], hseg), ChFrame<>(e * off, rot));
                }
                b->EnableCollision(true);
            }
            hmin = std::min(dims[0], 0.5 * hseg);
            break;
        }
        case 3:
            b = chrono_types::make_shared<ChBodyEasyEllipsoid>(ChVector3d(2 * dims[0], 2 * dims[1], 2 * dims[2]), rho, true, col, mat);
            hmin = std::min(dims[0], std::min(dims[1], dims[2]));
            break;
        case 4: {
            std::vector<ChVector3d> v;
            for (int i = 0; i < npts; i++)
                v.push_back(ChVector3d(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]));
            if (v.size() < 4)
                throw std::runtime_error("convex hull needs at least 4 points");
            hmin = 0.5 * BoxExtentMin(v);
            b = chrono_types::make_shared<ChBodyEasyConvexHull>(v, rho, true, col, mat);
            break;
        }
        case 5: {
            auto tm = ChTriangleMeshConnected::CreateFromWavefrontFile(path ? path : "", true, true);
            if (!tm)
                throw std::runtime_error(std::string("cannot read OBJ file ") + (path ? path : ""));
            if (dims[0] > 0 && dims[0] != 1.0)
                tm->Transform(VNULL, ChMatrix33<>(dims[0]));
            hmin = 0.5 * BoxExtentMin(tm->GetCoordsVertices());
            b = chrono_types::make_shared<ChBodyEasyMesh>(tm, rho, true, true, col, mat, 0.002);
            break;
        }
        case 6:
            b = chrono_types::make_shared<ChBody>();
            b->SetMass(1.0);
            b->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
            break;
        case 7: {
            // Capsule: dims = [radius, cylindrical_height, axis (0=X, 1=Y, 2=Z)].
            // Total end-to-end length is height + 2*radius; symmetric about COM at the origin.
            // Volume V = pi*R^2*H + (4/3)*pi*R^3.
            // Exact principal inertias about COM:
            //   I_axis = (1/2)*m_cyl*R^2 + (2/5)*m_sph*R^2
            //   I_orth = m_cyl*(R^2/4 + H^2/12) + m_sph*(2*R^2/5 + 3*R*H/8 + H^2/4)
            double radius = dims[0];
            double height = dims[1];
            if (!(radius > 0.0) || !(height >= 0.0))
                throw std::runtime_error("capsule requires radius > 0 and height >= 0");
            ChAxis ax = dims[2] < 0.5 ? ChAxis::X : (dims[2] < 1.5 ? ChAxis::Y : ChAxis::Z);
            double m_cyl = rho * CH_PI * radius * radius * height;
            double m_sph = rho * (4.0 / 3.0) * CH_PI * radius * radius * radius;
            double m_tot = m_cyl + m_sph;
            double i_axis = 0.5 * m_cyl * radius * radius + 0.4 * m_sph * radius * radius;
            double i_orth = m_cyl * (0.25 * radius * radius + (1.0 / 12.0) * height * height) +
                            m_sph * (0.4 * radius * radius + 0.375 * radius * height + 0.25 * height * height);
            ChQuaterniond rot = QUNIT;
            b = chrono_types::make_shared<ChBody>();
            b->SetMass(m_tot);
            switch (ax) {
                case ChAxis::X:
                    rot = QuatFromAngleY(CH_PI_2);
                    b->SetInertiaXX(ChVector3d(i_axis, i_orth, i_orth));
                    break;
                case ChAxis::Y:
                    rot = QuatFromAngleX(-CH_PI_2);
                    b->SetInertiaXX(ChVector3d(i_orth, i_axis, i_orth));
                    break;
                case ChAxis::Z:
                    rot = QUNIT;
                    b->SetInertiaXX(ChVector3d(i_orth, i_orth, i_axis));
                    break;
            }
            b->AddVisualShape(chrono_types::make_shared<ChVisualShapeCapsule>(radius, height), ChFrame<>(VNULL, rot));
            if (col) {
                b->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeCapsule>(mat, radius, height),
                                     ChFrame<>(VNULL, rot));
                b->EnableCollision(true);
            }
            hmin = radius;
            break;
        }
        case 8: {
            // Right circular cone: dims = [base_radius, height, axis (0=+X, 1=+Y, 2=+Z)].
            // Reference frame is centered at the geometric midpoint (base at -height/2, apex at +height/2 along +axis),
            // matching ChCone / ChCollisionShapeCone / ChVisualShapeCone. Because the true COM lies at h/4 from the
            // base (-height/4 in the reference frame), we use ChBodyAuxRef so collision/visuals sit in REF while
            // dynamics integrate about the exact physical COM:
            //   V = (1/3)*pi*R^2*H,  M = rho*V
            //   I_axis = (3/10)*M*R^2,  I_orth = (3/20)*M*R^2 + (3/80)*M*H^2
            double radius = dims[0];
            double height = dims[1];
            if (!(radius > 0.0) || !(height > 0.0))
                throw std::runtime_error("cone requires radius > 0 and height > 0");
            ChAxis ax = dims[2] < 0.5 ? ChAxis::X : (dims[2] < 1.5 ? ChAxis::Y : ChAxis::Z);
            double m_tot = rho * (CH_PI / 3.0) * radius * radius * height;
            double i_axis = 0.3 * m_tot * radius * radius;
            double i_orth = 0.15 * m_tot * radius * radius + 0.0375 * m_tot * height * height;
            ChQuaterniond rot = QUNIT;
            auto ar = chrono_types::make_shared<ChBodyAuxRef>();
            ar->SetMass(m_tot);
            switch (ax) {
                case ChAxis::X:
                    rot = QuatFromAngleY(CH_PI_2);
                    ar->SetInertiaXX(ChVector3d(i_axis, i_orth, i_orth));
                    break;
                case ChAxis::Y:
                    rot = QuatFromAngleX(-CH_PI_2);
                    ar->SetInertiaXX(ChVector3d(i_orth, i_axis, i_orth));
                    break;
                case ChAxis::Z:
                    rot = QUNIT;
                    ar->SetInertiaXX(ChVector3d(i_orth, i_orth, i_axis));
                    break;
            }
            ar->SetFrameCOMToRef(ChFrame<>(rot.Rotate(ChVector3d(0.0, 0.0, -0.25 * height)), QUNIT));
            ar->AddVisualShape(chrono_types::make_shared<ChVisualShapeCone>(radius, height), ChFrame<>(VNULL, rot));
            if (col) {
                ar->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeCone>(mat, radius, height),
                                      ChFrame<>(VNULL, rot));
                ar->EnableCollision(true);
            }
            b = ar;
            hmin = std::min(radius, 0.5 * height);
            break;
        }
        default:
            throw std::runtime_error("unknown body shape");
    }
    if (mass_mode == 1 && mass > 0) {
        double scale = mass / std::max(b->GetMass(), 1e-300);
        ChMatrix33<> J = b->GetInertia();
        b->SetMass(mass);
        b->SetInertia(J * scale);
    } else if (mass_mode == 2 || mass_mode == 3 || shape == 6) {
        b->SetMass(mass > 0 ? mass : 1.0);
        if (inertia) {
            b->SetInertiaXX(ChVector3d(inertia[0], inertia[1], inertia[2]));
            b->SetInertiaXY(ChVector3d(inertia[3], inertia[4], inertia[5]));
        }
    }
    // ChBodyEasyMesh is a ChBodyAuxRef with the reference at the mesh origin
    if (auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(b))
        ar->SetFrameRefToAbs(ChFrame<>(V(pos), ChQuaterniond(quat[0], quat[1], quat[2], quat[3]).GetNormalized()));
    else {
        b->SetPos(V(pos));
        b->SetRot(ChQuaterniond(quat[0], quat[1], quat[2], quat[3]).GetNormalized());
    }
    b->SetPosDt(V(vel));
    b->SetAngVelParent(V(angvel));
    b->SetFixed(fixed != 0);
    // before the body is added: the collision shapes are populated (with the margin of the model) when it joins the system
    if (col)
        AutoCollisionSize(s, *b, hmin);
    return s->AddBody(b);
    OMP_CATCH(-1)
}

// Standalone rigid heightfield body (no Chrono::Vehicle dependency): builds a watertight
// ChTriangleMeshConnected from the regular (nx, ny) elevation grid on [-lx/2, +lx/2] x [-ly/2, +ly/2]
// with row-major heights[iy * nx + ix], CCW upward (+Z) face winding, averaged smooth vertex normals,
// and ChCollisionShapeTriangleMesh with sphere-swept thickness `swept_radius` (< 0 defaults to 0.002 m).
int omp_body_add_heightfield(OmpSys* s, int nx, int ny, double lx, double ly, const double* heights,
                             const double pos[3], const double quat[4], int fixed, double mass, double swept_radius,
                             double friction, double restitution, double young, double rolling, double spinning) {
    OMP_TRY
    if (!s)
        throw std::runtime_error("null system");
    if (nx < 2 || ny < 2)
        throw std::runtime_error("heightfield requires nx >= 2 and ny >= 2");
    if (!(lx > 0.0) || !(ly > 0.0))
        throw std::runtime_error("heightfield requires lx > 0 and ly > 0");
    if (!heights)
        throw std::runtime_error("heightfield heights pointer is null");

    const size_t n_verts = (size_t)nx * (size_t)ny;
    const size_t n_faces = 2 * (size_t)(nx - 1) * (size_t)(ny - 1);
    const double dx = lx / (double)(nx - 1);
    const double dy = ly / (double)(ny - 1);
    const double inv_nx = 1.0 / (double)(nx - 1);
    const double inv_ny = 1.0 / (double)(ny - 1);

    auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    auto& verts = trimesh->GetCoordsVertices();
    auto& norms = trimesh->GetCoordsNormals();
    auto& uvs = trimesh->GetCoordsUV();
    auto& idx_v = trimesh->GetIndicesVertices();
    auto& idx_n = trimesh->GetIndicesNormals();
    auto& idx_uv = trimesh->GetIndicesUV();

    verts.resize(n_verts);
    norms.assign(n_verts, ChVector3d(0.0, 0.0, 0.0));
    uvs.resize(n_verts);
    idx_v.resize(n_faces);
    idx_n.resize(n_faces);
    idx_uv.resize(n_faces);

    double z_min = std::numeric_limits<double>::infinity();
    double z_max = -std::numeric_limits<double>::infinity();
    for (int iy = 0; iy < ny; ++iy) {
        const double y = -0.5 * ly + (double)iy * dy;
        const double v_uv = (double)iy * inv_ny;
        for (int ix = 0; ix < nx; ++ix) {
            const size_t iv = (size_t)iy * (size_t)nx + (size_t)ix;
            const double z = heights[iv];
            if (!std::isfinite(z))
                throw std::runtime_error("heightfield contains non-finite elevation");
            const double x = -0.5 * lx + (double)ix * dx;
            verts[iv] = ChVector3d(x, y, z);
            uvs[iv] = ChVector2d((double)ix * inv_nx, v_uv);
            z_min = std::min(z_min, z);
            z_max = std::max(z_max, z);
        }
    }

    // Two CCW triangles per grid cell sharing vertices (v00, v10, v01, v11) with outward +Z normals.
    size_t it = 0;
    for (int iy = 0; iy < ny - 1; ++iy) {
        for (int ix = 0; ix < nx - 1; ++ix) {
            const int v00 = iy * nx + ix;
            const int v10 = v00 + 1;
            const int v01 = v00 + nx;
            const int v11 = v01 + 1;

            const ChVector3i t1(v00, v10, v11);
            idx_v[it] = t1;
            idx_n[it] = t1;
            idx_uv[it] = t1;
            ChVector3d n1 = Vcross(verts[v10] - verts[v00], verts[v11] - verts[v00]);
            double l1 = n1.Length();
            if (l1 > 1e-18)
                n1 /= l1;
            norms[v00] += n1;
            norms[v10] += n1;
            norms[v11] += n1;
            ++it;

            const ChVector3i t2(v00, v11, v01);
            idx_v[it] = t2;
            idx_n[it] = t2;
            idx_uv[it] = t2;
            ChVector3d n2 = Vcross(verts[v11] - verts[v00], verts[v01] - verts[v00]);
            double l2 = n2.Length();
            if (l2 > 1e-18)
                n2 /= l2;
            norms[v00] += n2;
            norms[v11] += n2;
            norms[v01] += n2;
            ++it;
        }
    }

    for (size_t iv = 0; iv < n_verts; ++iv) {
        double len = norms[iv].Length();
        norms[iv] = len > 1e-18 ? (norms[iv] / len) : ChVector3d(0.0, 0.0, 1.0);
    }

    auto mat = s->Mat(friction, restitution, young, rolling, spinning);
    const double r_sweep = swept_radius < 0.0 ? 0.002 : swept_radius;
    const bool is_fixed = fixed != 0;

    auto b = chrono_types::make_shared<ChBody>();
    b->SetFixed(is_fixed);
    if (!is_fixed) {
        const double m = mass > 0.0 ? mass : 1.0;
        const double lz = std::max(z_max - z_min, 1e-3);
        b->SetMass(m);
        b->SetInertiaXX(ChVector3d((1.0 / 12.0) * m * (ly * ly + lz * lz), (1.0 / 12.0) * m * (lx * lx + lz * lz),
                                   (1.0 / 12.0) * m * (lx * lx + ly * ly)));
    } else {
        b->SetMass(1.0);
        b->SetInertiaXX(ChVector3d(1.0, 1.0, 1.0));
    }

    b->SetPos(pos ? V(pos) : VNULL);
    b->SetRot(quat ? ChQuaterniond(quat[0], quat[1], quat[2], quat[3]).GetNormalized() : QUNIT);

    auto vshape = chrono_types::make_shared<ChVisualShapeTriangleMesh>();
    vshape->SetMesh(trimesh);
    vshape->SetName("heightfield");
    b->AddVisualShape(vshape);

    auto cshape = chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, trimesh, is_fixed, false, r_sweep);
    b->AddCollisionShape(cshape);
    b->EnableCollision(true);

    AutoCollisionSize(s, *b, 0.5 * std::min(dx, dy));
    return s->AddBody(b);
    OMP_CATCH(-1)
}

void omp_body_collision(OmpSys* s, int body, double out[4]) {
    for (int k = 0; k < 4; k++)
        out[k] = 0;
    // (an invalid id throws: no exception may cross the C interface; the outputs stay 0)
    try {
        auto b = s->Body(body);
        auto cm = b->GetCollisionModel();
        if (!cm)
            return;
        out[0] = cm->GetEnvelope();
        out[1] = cm->GetSafeMargin();
        out[2] = cm->GetNumShapes();
        out[3] = b->IsCollisionEnabled() ? 1.0 : 0.0;
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown Chrono error";
    }
}

void omp_set_collision_split(OmpSys* s, int boxes) {
    s->split_boxes = boxes != 0;
}

void omp_body_get(OmpSys* s, int body, double out[16]) {
    std::fill(out, out + 16, 0.0);
    if (!s)
        return;
    try {
        auto b = s->Body(body);
        ChVector3d p;
        ChQuaterniond q;
        if (auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(b)) {
            p = ar->GetFrameRefToAbs().GetPos();
            q = ar->GetFrameRefToAbs().GetRot();
        } else {
            p = b->GetPos();
            q = b->GetRot();
        }
        auto v = b->GetPosDt();
        auto w = b->GetAngVelParent();
        auto a = b->GetPosDt2();
        if (auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(b)) {
            // velocity and acceleration of the reference point (the reported position), not of the COM
            v = ar->GetFrameRefToAbs().GetPosDt();
            a = ar->GetFrameRefToAbs().GetPosDt2();
        }
        double vals[16] = {p.x(), p.y(), p.z(), q.e0(), q.e1(), q.e2(), q.e3(), v.x(),
                           v.y(), v.z(), w.x(), w.y(), w.z(), a.x(), a.y(), a.z()};
        std::memcpy(out, vals, sizeof(vals));
    } catch (const std::exception& e) {
        s->err = e.what();  // no exception may cross the C interface; the outputs stay 0
    } catch (...) {
        s->err = "unknown error in omp_body_get";
    }
}

// Mesh bodies are ChBodyAuxRef: moves the center of mass to `com` (reference frame, no rotation)
// while the reference frame stays put. Call after the mass and inertia have been set.
int omp_body_set_com(OmpSys* s, int body, const double com[3]) {
    OMP_TRY
    auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(s->Body(body));
    if (!ar)
        throw std::runtime_error("the center of mass can only be moved on mesh bodies");
    ar->SetFrameCOMToRef(ChFrame<>(V(com), QUNIT));
    return 0;
    OMP_CATCH(-1)
}

#ifdef OMP_HAVE_MULTICORE
// Chrono::Multicore keeps per-body contact forces only after a step: SMC fills its body → contact map
// during the step; NSC computes them from the contact impulses on request (CalculateContactForces, here
// once per step for all bodies). False when there is no entry for the body.
static bool MulticoreContactsReady(OmpSys* s, ChBody* b) {
    auto* ms = static_cast<ChSystemMulticore*>(&s->sys);
    auto* dm = ms->data_manager;
    if (s->nsc) {
        // (ChSystemMulticore does not count its steps: the time identifies the step)
        if (!dm->cd_data)
            return false;
        // the contact Jacobian and impulses of the last step (none before the first step with contacts)
        if (dm->cd_data->num_rigid_contacts > 0 &&
            (dm->host_data.D.rows() < 6 * (Eigen::Index)dm->num_rigid_bodies ||
             dm->host_data.D.cols() < (Eigen::Index)dm->num_unilaterals ||
             dm->host_data.gamma.size() < (Eigen::Index)dm->num_unilaterals))
            return false;
        const double t = s->sys.GetChTime();
        if (s->nsc_forces_time != t) {
            ms->CalculateContactForces();
            s->nsc_forces_time = t;
        }
        return 6 * (size_t)b->GetIndex() + 5 < (size_t)dm->host_data.Fc.size();
    }
    return b->GetIndex() < dm->host_data.ct_body_map.size();
}
#endif

void omp_body_get_ext(OmpSys* s, int body, double out[12]) {
    std::fill(out, out + 12, 0.0);
    if (!s)
        return;
    try {
        auto b = s->Body(body);
        auto al = b->GetAngAccParent();
        ChVector3d cf(0), ct(0);
        bool contacts_ready = true;
#ifdef OMP_HAVE_MULTICORE
        if (s->multicore)
            contacts_ready = MulticoreContactsReady(s, b.get());
#endif
        if (auto cc = s->sys.GetContactContainer(); cc && contacts_ready) {
            cf = cc->GetContactableForce(b.get());
            ct = cc->GetContactableTorque(b.get());
        }
        auto v = b->GetPosDt();
        auto wl = b->GetAngVelLocal();
        double ke = 0.5 * b->GetMass() * v.Length2() + 0.5 * wl.eigen().dot((b->GetInertia() * wl).eigen());
        double pe = -b->GetMass() * s->sys.GetGravitationalAcceleration().Dot(b->GetPos());
        double vals[12] = {al.x(), al.y(), al.z(), cf.x(), cf.y(), cf.z(), ct.x(), ct.y(), ct.z(), ke, b->GetMass(), pe};
        std::memcpy(out, vals, sizeof(vals));
    } catch (const std::exception& e) {
        s->err = e.what();  // no exception may cross the C interface; the outputs stay 0
    } catch (...) {
        s->err = "unknown error in omp_body_get_ext";
    }
}

// Concentrated body force or torque applied via ChLoadContainer so that global-frame forces
// acting at global application points re-evaluate (point - pos(q)) x F and R(q)^T at every
// Newton iterate q(T+h), rather than freezing the lever arm and body-local torque at q(T).
class OmpLoadBody : public ChLoadCustom {
  public:
    OmpLoadBody(const OmpSys* sys, std::shared_ptr<ChBody> body, std::shared_ptr<ChFunction> fn,
                const ChVector3d& dir, const ChVector3d& point, bool local, bool is_torque)
        : ChLoadCustom(body),
          m_sys(sys),
          m_fn(std::move(fn)),
          m_dir(dir),
          m_point(point),
          m_local(local),
          m_is_torque(is_torque),
          m_scale(1.0) {}

    bool SupportsCheckpoint() const override { return true; }
    OmpLoadBody* Clone() const override { return new OmpLoadBody(*this); }

    void LoadIntLoadResidual_F(ChVectorDynamic<>& R, const double c) override {
        // Refresh load_Q directly from m_fn before assembling the residual so forces set via
        // omp_function_set_const / omp_function_set_override take effect on the current step
        // without invalidating ChSystem::is_updated (which would re-run full OpenMP System::Update).
        ComputeQ(nullptr, nullptr);
        ChLoadCustom::LoadIntLoadResidual_F(R, c);
    }

    void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        auto mbody = std::dynamic_pointer_cast<ChBody>(this->loadable);
        if (!mbody || !mbody->Variables().IsActive()) {
            load_Q.setZero();
            return;
        }
        ChCoordsys<> bodycoord = mbody->GetCoordsys();
        if (state_x && state_x->size() >= 7) {
            bodycoord.pos = ChVector3d((*state_x)(0), (*state_x)(1), (*state_x)(2));
            bodycoord.rot = ChQuaterniond((*state_x)(3), (*state_x)(4), (*state_x)(5), (*state_x)(6));
        }

        const double scale = m_sys->load_scale * m_fn->GetVal(m_sys->sys.GetChTime());
        if (m_is_torque) {
            const ChVector3d t_scaled = m_dir * scale;
            const ChVector3d loc_torque = m_local ? t_scaled : bodycoord.rot.RotateBack(t_scaled);
            load_Q.segment(0, 3).setZero();
            load_Q.segment(3, 3) = loc_torque.eigen();
        } else {
            const ChVector3d f_scaled = m_dir * scale;
            const ChVector3d abs_force = m_local ? bodycoord.rot.Rotate(f_scaled) : f_scaled;
            const ChVector3d loc_torque =
                m_local ? Vcross(m_point, f_scaled)
                        : bodycoord.rot.RotateBack(Vcross(m_point - bodycoord.pos, abs_force));
            load_Q.segment(0, 3) = abs_force.eigen();
            load_Q.segment(3, 3) = loc_torque.eigen();
        }
    }

  private:
    bool IsStiff() override { return false; }

    void Update(double time, UpdateFlags update_flags) override {
        auto mbody = std::dynamic_pointer_cast<ChBody>(this->loadable);
        if (!mbody || !mbody->Variables().IsActive())
            return;
        m_fn->Update(time);
        m_scale = m_sys->load_scale * m_fn->GetVal(time);
        ChLoadCustom::Update(time, update_flags);
    }

    const OmpSys* m_sys;
    std::shared_ptr<ChFunction> m_fn;
    ChVector3d m_dir;
    ChVector3d m_point;
    bool m_local;
    bool m_is_torque;
    double m_scale;
};

int omp_body_load(OmpSys* s, int body, int is_torque, const double point[3], const double dir[3], int local, int fn) {
    OMP_TRY
    auto b = s->Body(body);
    auto f = s->Fn(fn);
    ChVector3d d = V(dir), pt = V(point);
    bool loc = local != 0;
    if (loc) {
        // local vectors are given in the body's reference frame; ChBody coordinates are in the
        // COM frame, which differs for mesh bodies (ChBodyAuxRef)
        if (auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(b)) {
            const auto& c2r = ar->GetFrameCOMToRef();
            pt = c2r.TransformPointParentToLocal(pt);
            d = c2r.TransformDirectionParentToLocal(d);
        }
    }
    auto load = chrono_types::make_shared<OmpLoadBody>(s, b, f, d, pt, loc, is_torque != 0);
    auto lc = s->Loads();
    lc->Add(load);
    return (int)lc->GetLoadList().size() - 1;
    OMP_CATCH(-1)
}

namespace {
// collects the contact points with their global-frame forces
struct OmpContactCollector : public ChContactContainer::ReportContactCallback {
    struct C {
        ChVector3d p, f;
        double m;
    };
    std::vector<C> list;
    bool OnReportContact(const ChVector3d& pA, const ChVector3d& pB, const ChMatrix33<>& plane_coord, double,
                         double, const ChVector3d& react_forces, const ChVector3d&, ChContactable*, ChContactable*,
                         int) override {
        // force on the second object, in the absolute frame
        ChVector3d f = plane_coord * react_forces;
        double m = f.Length();
        if (m > 0)
            list.push_back({0.5 * (pA + pB), f, m});
        return true;
    }
};
}  // namespace

int omp_contacts(OmpSys* s, int cap, double* out) {
    OMP_TRY
    auto cc = s->sys.GetContactContainer();
    if (!cc || cap <= 0)
        return 0;
    auto cb = chrono_types::make_shared<OmpContactCollector>();
    cc->ReportAllContacts(cb);
    auto& l = cb->list;
    size_t n = std::min<size_t>(l.size(), (size_t)cap);
    std::partial_sort(l.begin(), l.begin() + n, l.end(),
                      [](const OmpContactCollector::C& a, const OmpContactCollector::C& b) { return a.m > b.m; });
    for (size_t i = 0; i < n; i++) {
        out[6 * i] = l[i].p.x();
        out[6 * i + 1] = l[i].p.y();
        out[6 * i + 2] = l[i].p.z();
        out[6 * i + 3] = l[i].f.x();
        out[6 * i + 4] = l[i].f.y();
        out[6 * i + 5] = l[i].f.z();
    }
    return (int)n;
    OMP_CATCH(0)
}

void omp_energy(OmpSys* s, double out[4]) {
    double ke = 0, ks = 0, pe = 0;
    double ext[12];
    for (int i = 0; i < (int)s->bodies.size(); i++) {
        if (s->bodies[i]->IsFixed())
            continue;
        omp_body_get_ext(s, i, ext);
        ke += ext[9];
        pe += ext[11];
    }
    // particle clouds (ChParticleCloud): identical particles of the cloud's mass and inertia
    ChVector3d g = s->sys.GetGravitationalAcceleration();
    for (auto& c : s->clouds) {
        double m = c->GetMass();
        ChVector3d J = c->GetInertiaXX();  // spheres: no products of inertia
        for (unsigned int i = 0; i < c->GetNumParticles(); i++) {
            auto& p = c->Particle(i);
            auto wl = p.GetAngVelLocal();
            ke += 0.5 * m * p.GetPosDt().Length2() + 0.5 * (J.x() * wl.x() * wl.x() + J.y() * wl.y() * wl.y() + J.z() * wl.z() * wl.z());
            pe -= m * g.Dot(p.GetPos());
        }
    }
    for (auto& sh : s->shafts)
        if (!sh->IsFixed())
            ks += 0.5 * sh->GetInertia() * sh->GetPosDt() * sh->GetPosDt();
    out[0] = ke;
    out[1] = ks;
    out[2] = pe;
    out[3] = s->sys.GetNumContacts();
}

namespace {
// contact statistics: count, deepest penetration, strongest and summed normal force; optionally the
// number of contacts of one contactable
struct OmpContactStats : public ChContactContainer::ReportContactCallback {
    ChContactable* target = nullptr;
    int n = 0, n_target = 0;
    double max_pen = 0, max_fn = 0, sum_fn = 0;
    bool OnReportContact(const ChVector3d&, const ChVector3d&, const ChMatrix33<>&, double distance, double,
                         const ChVector3d& react_forces, const ChVector3d&, ChContactable* objA, ChContactable* objB,
                         int) override {
        n++;
        max_pen = std::max(max_pen, -distance);
        double fn = std::abs(react_forces.x());  // contact frame: X is the normal
        max_fn = std::max(max_fn, fn);
        sum_fn += fn;
        if (target && (objA == target || objB == target))
            n_target++;
        return true;
    }
};
}  // namespace

void omp_contact_stats(OmpSys* s, int body, double out[5]) {
    for (int i = 0; i < 5; i++)
        out[i] = 0;
    try {
        auto cc = s->sys.GetContactContainer();
        if (!cc)
            return;
        auto cb = chrono_types::make_shared<OmpContactStats>();
        if (body >= 0 && body < (int)s->bodies.size())
            cb->target = s->bodies[body].get();
        cc->ReportAllContacts(cb);
        out[0] = cb->n;
        out[1] = cb->max_pen;
        out[2] = cb->max_fn;
        out[3] = cb->sum_fn;
        out[4] = cb->n_target;
    } catch (...) {
    }
}

void omp_solver_stats(OmpSys* s, double out[5]) {
    for (int i = 0; i < 5; i++)
        out[i] = 0;
    try {
        if (auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper()))
            out[0] = ti->GetNumStepIterations();
        if (auto it = std::dynamic_pointer_cast<ChIterativeSolver>(s->sys.GetSolver())) {
            out[1] = it->GetIterations();
            // before the first solve some solvers hold a start value (1e30) as their error: no residual yet
            double err = it->GetError();
            out[2] = (out[1] > 0 && std::isfinite(err) && err < 1e29) ? err : 0;
        }
        out[3] = s->sys.GetTimerStep();
        out[4] = s->sys.GetRTF();
    } catch (...) {
    }
}

double omp_max_violation(OmpSys* s) {
    double mx = 0;
    try {
        for (auto& l : s->sys.GetLinks()) {
            auto c = l->GetConstraintViolation();
            if (c.size() > 0) {
                double n = c.norm();
                if (std::isfinite(n))
                    mx = std::max(mx, n);
            }
        }
    } catch (...) {
    }
    return mx;
}

double omp_elastic_energy(OmpSys* s) {
    double e = 0;
    for (auto& it : s->items) {
        try {
            if (it.kind == ItemKind::Tsda) {
                // linear law only (it.k is NaN for a force table)
                auto l = std::static_pointer_cast<ChLinkTSDA>(it.obj);
                double d = l->GetLength() - l->GetRestLength();
                if (std::isfinite(it.k))
                    e += 0.5 * it.k * d * d;
            } else if (it.kind == ItemKind::Rsda) {
                auto l = std::static_pointer_cast<ChLinkRSDA>(it.obj);
                double a = l->GetAngle();  // deflection from the rest angle
                e += 0.5 * l->GetSpringCoefficient() * a * a;
            } else if (it.kind == ItemKind::ShaftCouple && it.subtype == 0 && it.sa && it.sb) {
                double a = it.sa->GetPos() - it.sb->GetPos() - it.phase;
                e += 0.5 * it.k * a * a;
            }
        } catch (...) {
        }
    }
    return e;
}

int omp_conveyor_add(OmpSys* s, const double pos[3], const double quat[4], double lx, double ly, double lz,
                     double speed, double friction) {
    OMP_TRY
    auto c = chrono_types::make_shared<ChConveyor>(lx, ly, lz);
    c->SetPos(V(pos));
    c->SetRot(ChQuaterniond(quat[0], quat[1], quat[2], quat[3]).GetNormalized());
    c->SetMaterialSurface(s->Mat(friction, 0.1, 2e7));
    c->SetConveyorSpeed(speed);
    c->SetFixed(true);
    s->sys.Add(c);
    return 0;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- links

int omp_joint_add(OmpSys* s, int type, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                  const double pos2[3], const double* extra, int nextra) {
    OMP_TRY
    auto X = [&](int i, double d = 0.0) { return (extra && i < nextra) ? extra[i] : d; };
    auto fa = s->Frame(ka, ia);
    auto fb = s->Frame(kb, ib);
    const bool inert = Immovable(fa, fb);  // both sides fixed: no link is added (its item reads zeros)
    ChFrame<> fr(V(pos), QuatZ(V(axis)));
    std::shared_ptr<ChPhysicsItem> link;
    auto mate = [&](std::shared_ptr<ChLinkMateGeneric> l) {
        l->Initialize(fa, fb, fr);
        link = l;
    };
    auto lock = [&](std::shared_ptr<ChLinkLock> l) {
        l->Initialize(AsBody(fa, "this joint type"), AsBody(fb, "this joint type"), fr);
        link = l;
    };
    switch (type) {
        case 0: mate(chrono_types::make_shared<ChLinkMateRevolute>()); break;
        case 1: mate(chrono_types::make_shared<ChLinkMateSpherical>()); break;
        case 2: mate(chrono_types::make_shared<ChLinkMatePrismatic>()); break;
        case 3: mate(chrono_types::make_shared<ChLinkMateCylindrical>()); break;
        case 4: {
            auto l = chrono_types::make_shared<ChLinkUniversal>();
            // extra = shaft direction of B: the cross arm on A (frame X) is perpendicular to the shaft
            // of A (axis) and the arm on B (frame Y) to the shaft of B. Without it (or with collinear
            // shafts) both arms are perpendicular to the axis, as before.
            ChVector3d sa = V(axis).GetNormalized(), sb(X(0), X(1), X(2));
            if (sb.Length() > 1e-12 && Vcross(sa, sb.GetNormalized()).Length() > 1e-6) {
                sb.Normalize();
                ChVector3d ax = Vcross(sa, sb).GetNormalized();
                ChVector3d ay = Vcross(sb, ax).GetNormalized();
                ChMatrix33<> R(ax, ay, Vcross(ax, ay));
                fr = ChFrame<>(V(pos), R.GetQuaternion());
            }
            l->Initialize(AsBody(fa, "universal joint"), AsBody(fb, "universal joint"), fr);
            link = l;
            break;
        }
        case 5: mate(chrono_types::make_shared<ChLinkMateFix>()); break;
        case 6: {
            auto l = chrono_types::make_shared<ChLinkDistance>();
            l->Initialize(fa, fb, false, V(pos), V(pos2));
            link = l;
            break;
        }
        case 7: mate(chrono_types::make_shared<ChLinkMatePlanar>()); break;
        case 8: mate(chrono_types::make_shared<ChLinkMateParallel>()); break;
        case 9: {
            auto l = chrono_types::make_shared<ChLinkMateOrthogonal>();
            auto R = fr.GetRotMat();
            l->Initialize(fa, fb, false, fr.GetPos(), fr.GetPos(), R.GetAxisZ(), R.GetAxisX());
            link = l;
            break;
        }
        case 10: {
            auto l = chrono_types::make_shared<ChLinkMateDistanceZ>();
            l->Initialize(fa, fb, fr);
            l->SetDistance(X(0));
            link = l;
            break;
        }
        case 11: lock(chrono_types::make_shared<ChLinkLockPointLine>()); break;
        case 12: lock(chrono_types::make_shared<ChLinkLockPointPlane>()); break;
        case 13: lock(chrono_types::make_shared<ChLinkLockOldham>()); break;
        case 14: lock(chrono_types::make_shared<ChLinkLockRevolutePrismatic>()); break;
        case 15: lock(chrono_types::make_shared<ChLinkLockAlign>()); break;
        case 16: {
            auto l = chrono_types::make_shared<ChLinkMateGeneric>(X(0) > 0.5, X(1) > 0.5, X(2) > 0.5, X(3) > 0.5, X(4) > 0.5, X(5) > 0.5);
            mate(l);
            break;
        }
        case 17: {
            auto l = chrono_types::make_shared<ChLinkLockRevolute>();
            lock(l);
            l->LimitRz().SetActive(true);
            l->LimitRz().SetMin(X(0, -1));
            l->LimitRz().SetMax(X(1, 1));
            if (!inert) {
                s->limits.push_back(&l->LimitRz().constr_lower);
                s->limits.push_back(&l->LimitRz().constr_upper);
            }
            break;
        }
        case 18: {
            auto l = chrono_types::make_shared<ChLinkLockPrismatic>();
            lock(l);
            l->LimitZ().SetActive(true);
            l->LimitZ().SetMin(X(0, -1));
            l->LimitZ().SetMax(X(1, 1));
            if (!inert) {
                s->limits.push_back(&l->LimitZ().constr_lower);
                s->limits.push_back(&l->LimitZ().constr_upper);
            }
            break;
        }
        case 19: {
            auto l = chrono_types::make_shared<ChLinkRevoluteSpherical>();
            l->Initialize(AsBody(fa, "revolute-spherical"), AsBody(fb, "revolute-spherical"), false, V(pos), V(axis), V(pos2), true);
            link = l;
            break;
        }
        case 20: {
            auto l = chrono_types::make_shared<ChLinkRevoluteTranslational>();
            // ChLinkRevoluteTranslational keeps the distance along its dirX2 and leaves the translation
            // along dirY2 free: dirY2 = the translation direction (normal to the revolute axis), dirX2 =
            // the direction of the massless link, normal to both
            ChVector3d t(X(0, 1), X(1, 0), X(2, 0));
            ChVector3d z = V(axis).GetNormalized();
            t = t - z * Vdot(t, z);
            if (t.Length() < 1e-9)
                t = Vcross(z, ChVector3d(0, 1, 0)).Length() > 1e-9 ? Vcross(z, ChVector3d(0, 1, 0)) : Vcross(z, ChVector3d(1, 0, 0));
            t.Normalize();
            ChVector3d lx = Vcross(t, z).GetNormalized();
            l->Initialize(AsBody(fa, "revolute-translational"), AsBody(fb, "revolute-translational"), false, V(pos), z, V(pos2), lx, t, true);
            link = l;
            break;
        }
        default:
            throw std::runtime_error("unknown joint type");
    }
    if (inert)
        return s->AddItem(ItemKind::Joint, type, nullptr);
    s->sys.Add(link);
    return s->AddItem(ItemKind::Joint, type, link);
    OMP_CATCH(-1)
}

namespace {
class TableSpring : public ChLinkTSDA::ForceFunctor {
  public:
    TableSpring(std::shared_ptr<ChFunction> f, double c, std::shared_ptr<ChFunction> act) : f(f), c(c), act(act) {}
    virtual double evaluate(double time, double rest_length, double length, double vel, const ChLinkTSDA& link) override {
        double F = -f->GetVal(length - rest_length) - c * vel;
        if (act)
            F += act->GetVal(time);
        return F;
    }
    std::shared_ptr<ChFunction> f;
    double c;
    std::shared_ptr<ChFunction> act;
};

// ChShaftsTorsionSpring with a rest phase (the explicit spring of the VI solvers; Chrono's class has none)
class PhasedTorsionSpring : public ChShaftsTorsionSpring {
  public:
    double phase = 0;

  private:
    virtual double ComputeTorque() override {
        return -((GetRelativePos() - phase) * GetTorsionalStiffness() + GetRelativePosDt() * GetTorsionalDamping());
    }
};
}  // namespace

int omp_tsda_add(OmpSys* s, int ia, int ib, const double pa[3], const double pb[3], double k, double c, double l0,
                 int fn_force, int fn_defl) {
    OMP_TRY
    auto l = chrono_types::make_shared<ChLinkTSDA>();
    l->Initialize(s->Body(ia), s->Body(ib), false, V(pa), V(pb));
    if (l0 >= 0)
        l->SetRestLength(l0);
    if (fn_defl >= 0) {
        l->RegisterForceFunctor(chrono_types::make_shared<TableSpring>(s->Fn(fn_defl), c, fn_force >= 0 ? s->Fn(fn_force) : nullptr));
    } else {
        l->SetSpringCoefficient(k);
        l->SetDampingCoefficient(c);
        if (fn_force >= 0) {
            auto f = s->Fn(fn_force);
            s->prestep.push_back([l, f](double t) { l->SetActuatorForce(f->GetVal(t)); });
        }
    }
    s->sys.AddLink(l);
    int id = s->AddItem(ItemKind::Tsda, 0, l);
    // stiffness of the elastic energy (none for a force table)
    s->items[id].k = fn_defl >= 0 ? std::numeric_limits<double>::quiet_NaN() : k;
    return id;
    OMP_CATCH(-1)
}

int omp_rsda_add(OmpSys* s, int ia, int ib, const double pos[3], const double axis[3], double k, double c,
                 double angle0, int fn_torque) {
    OMP_TRY
    auto l = chrono_types::make_shared<ChLinkRSDA>();
    l->Initialize(s->Body(ia), s->Body(ib), ChFrame<>(V(pos), QuatZ(V(axis))));
    l->SetSpringCoefficient(k);
    l->SetDampingCoefficient(c);
    l->SetRestAngle(angle0);
    if (fn_torque >= 0) {
        auto f = s->Fn(fn_torque);
        s->prestep.push_back([l, f](double t) { l->SetActuatorTorque(f->GetVal(t)); });
    }
    s->sys.AddLink(l);
    return s->AddItem(ItemKind::Rsda, 0, l);
    OMP_CATCH(-1)
}

int omp_bushing_add(OmpSys* s, int type, int ia, int ib, const double pos[3], const double axis[3], const double k[6],
                    const double c[6]) {
    OMP_TRY
    ChFrame<> fr(V(pos), QuatZ(V(axis)));
    std::shared_ptr<ChLoadBodyBody> b;
    if (type == 1) {
        b = chrono_types::make_shared<ChLoadBodyBodyBushingSpherical>(s->Body(ia), s->Body(ib), fr, ChVector3d(k[0], k[1], k[2]),
                                                                     ChVector3d(c[0], c[1], c[2]));
    } else if (type == 2) {
        // elastic-plastic translations: k[3..5] carry the plastic yield forces
        b = chrono_types::make_shared<ChLoadBodyBodyBushingPlastic>(s->Body(ia), s->Body(ib), fr, ChVector3d(k[0], k[1], k[2]),
                                                                   ChVector3d(c[0], c[1], c[2]), ChVector3d(k[3], k[4], k[5]));
    } else if (type == 3) {
        b = chrono_types::make_shared<ChLoadBodyBodyBushingMate>(s->Body(ia), s->Body(ib), fr, ChVector3d(k[0], k[1], k[2]),
                                                                ChVector3d(c[0], c[1], c[2]), ChVector3d(k[3], k[4], k[5]),
                                                                ChVector3d(c[3], c[4], c[5]));
    } else {
        ChMatrix66d K, R;
        K.setZero();
        R.setZero();
        for (int i = 0; i < 6; i++) {
            K(i, i) = k[i];
            R(i, i) = c[i];
        }
        b = chrono_types::make_shared<ChLoadBodyBodyBushingGeneric>(s->Body(ia), s->Body(ib), fr, K, R);
    }
    s->Loads()->Add(b);
    int id = s->AddItem(ItemKind::Bushing, type, nullptr);
    s->items[id].load = b;
    return id;
    OMP_CATCH(-1)
}

// Body-body load with a force law given by a callback (see omp_bodybody_law_add).
class OmpLoadBodyBodyLaw : public ChLoadBodyBody {
  public:
    OmpLoadBodyBodyLaw(std::shared_ptr<ChBody> a, std::shared_ptr<ChBody> b, const ChFrame<>& abs_frame,
                       omp_bodybody_law_fn fn, std::shared_ptr<void> context, int n_diag)
        : ChLoadBodyBody(a, b, abs_frame), law(fn), ctx(std::move(context)), ndiag(n_diag) {}

    virtual OmpLoadBodyBodyLaw* Clone() const override { return new OmpLoadBodyBodyLaw(*this); }

    // state-dependent force: the solver gets its (numerical) stiffness and damping matrices
    virtual bool IsStiff() override { return true; }

    // relative motion of frame A w.r.t. frame B, in B: position, rotation (tilts of the Z axis of A about X and Y,
    // angle of the X axis of A about Z), velocity, angular velocity, time
    static void Input(const ChFrameMoving<>& rel, double t, double in[13]) {
        ChVector3d xa = rel.GetRot().GetAxisX(), za = rel.GetRot().GetAxisZ();
        ChVector3d p = rel.GetPos(), v = rel.GetPosDt(), w = rel.GetAngVelParent();
        const double vals[13] = {p.x(), p.y(), p.z(), -za.y(), za.x(), std::atan2(xa.y(), xa.x()),
                                 v.x(), v.y(), v.z(), w.x(),   w.y(),  w.z(), t};
        for (int k = 0; k < 13; k++)
            in[k] = vals[k];
    }

    virtual void ComputeBodyBodyForceTorque(const ChFrameMoving<>& rel_AB,
                                            ChVector3d& loc_force,
                                            ChVector3d& loc_torque) override {
        double in[13];
        double out[6] = {0, 0, 0, 0, 0, 0};
        Input(rel_AB, GetBodyA()->GetChTime(), in);
        law(ctx.get(), 0, in, out, 6);
        // the law gives the wrench on A; ChLoadBodyBody expects the one on B
        loc_force = ChVector3d(-out[0], -out[1], -out[2]);
        loc_torque = ChVector3d(-out[3], -out[4], -out[5]);
    }

    // law input at the current body states
    void CurrentInput(double in[13]) {
        ComputeQ(nullptr, nullptr);
        Input(frame_Aw >> frame_Bw.GetInverse(), GetBodyA()->GetChTime(), in);
    }

    omp_bodybody_law_fn law;
    std::shared_ptr<void> ctx;
    int ndiag;
};

int omp_bodybody_law_add(OmpSys* s, int ia, int ib, const double pos[3], const double axis[3],
                         omp_bodybody_law_fn law, omp_bodybody_free_fn free_fn, void* ctx, int ndiag) {
    // owns the context from here on, also when the load cannot be created
    std::shared_ptr<void> owner(ctx, [free_fn](void* p) {
        if (free_fn && p)
            free_fn(p);
    });
    OMP_TRY
    if (!law)
        throw std::runtime_error("body-body load: no force law");
    ChFrame<> fr(V(pos), QuatZ(V(axis)));
    auto l = chrono_types::make_shared<OmpLoadBodyBodyLaw>(s->Body(ia), s->Body(ib), fr, law, owner, std::max(ndiag, 0));
    s->Loads()->Add(l);
    // laws with internal state (cage angle of a rolling bearing) accept the state at the start of every step
    s->prestep.push_back([l](double) {
        double in[13];
        l->CurrentInput(in);
        l->law(l->ctx.get(), 2, in, nullptr, 0);
    });
    int id = s->AddItem(ItemKind::BodyLaw, 0, nullptr);
    s->items[id].load = l;
    return id;
    OMP_CATCH(-1)
}

int omp_coupling3d_add(OmpSys* s, int type, int ia, int ib, const double pos[3], const double axis[3], const double* p,
                       int np) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto ba = s->Body(ia);
    auto bb = s->Body(ib);
    std::shared_ptr<ChPhysicsItem> obj;
    ChQuaterniond qz = QuatZ(V(axis));
    // shaft axis given in body A's frame; the same physical direction in body B's frame (gears and pulleys)
    ChQuaterniond qzB = bb->GetRot().GetConjugate() * (ba->GetRot() * qz);
    switch (type) {
        case 0: {
            auto l = chrono_types::make_shared<ChLinkLockGear>();
            l->Initialize(ba, bb, ChFrame<>());
            l->SetFrameShaft1(ChFrame<>(VNULL, qz));
            l->SetFrameShaft2(ChFrame<>(VNULL, qzB));
            l->SetTransmissionRatio(P(0, 1) / std::max(P(1, 1), 1e-12));
            l->SetEpicyclic(P(2) > 0.5);
            l->SetEnforcePhase(true);
            l->SetPhaseAutomatically();
            l->SetPressureAngle(P(3, 20) * CH_DEG_TO_RAD);
            l->SetPitchAngle(P(4, 0) * CH_DEG_TO_RAD);
            obj = l;
            break;
        }
        case 1: {
            auto l = chrono_types::make_shared<ChLinkLockPulley>();
            l->Initialize(ba, bb, ChFrame<>());
            l->SetFrameShaft1(ChFrame<>(VNULL, qz));
            l->SetFrameShaft2(ChFrame<>(VNULL, qzB));
            l->SetRadius1(P(0, 0.1));
            l->SetRadius2(P(1, 0.1));
            l->SetEnforcePhase(true);
            l->SetPhaseAutomatically();
            obj = l;
            break;
        }
        case 2: {
            auto l = chrono_types::make_shared<ChLinkLockScrew>();
            l->Initialize(ba, bb, ChFrame<>(V(pos), qz));
            l->SetThread(P(0, 0.01));
            obj = l;
            break;
        }
        case 3: {
            auto l = chrono_types::make_shared<ChLinkMateRackPinion>();
            ChVector3d rdir(P(2, 1), P(3, 0), P(4, 0));
            l->Initialize(ba, bb, false, ChFrame<>(V(pos), qz), ChFrame<>(V(pos), QuatZ(rdir)));
            l->SetPinionRadius(P(0, 0.05));
            l->SetPressureAngle(P(1, 20) * CH_DEG_TO_RAD);
            // pinion frame: Z = pinion axis (body A local); rack frame: X = rack direction (body B local)
            ChMatrix33<> mr;
            mr.SetFromAxisX(rdir, V(axis));
            l->SetPinionFrame(ChFrame<>(ba->TransformPointParentToLocal(V(pos)), ba->GetRot().GetConjugate() * qz));
            // the rack frame origin must lie on the rack side of the pinion: ChLinkMateRackPinion puts
            // the contact point at pinion center + R toward it (the rack body's center of mass here; at
            // the pinion center the direction is undefined and the coupling degenerates)
            ChVector3d zp = V(axis).GetNormalized();
            ChVector3d xr = (rdir - zp * Vdot(rdir, zp)).GetNormalized();
            ChVector3d yr = Vcross(zp, xr);
            ChVector3d off = bb->GetPos() - V(pos);
            if (std::abs(Vdot(off, yr)) < 1e-9)
                throw std::runtime_error(
                    "rack and pinion: place the rack body's center beside the pinion (offset perpendicular to the rack "
                    "direction and to the pinion axis), on the side where the teeth mesh");
            l->SetRackFrame(ChFrame<>(VNULL, bb->GetRot().GetConjugate() * mr.GetQuaternion()));
            obj = l;
            break;
        }
        default:
            throw std::runtime_error("unknown coupling type");
    }
    s->sys.Add(obj);
    return s->AddItem(ItemKind::Coupling3d, type, obj);
    OMP_CATCH(-1)
}

int omp_motor_rot_add(OmpSys* s, int mode, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                      int fn, int guide) {
    OMP_TRY
    std::shared_ptr<ChLinkMotorRotation> m;
    switch (mode) {
        case 0: m = chrono_types::make_shared<ChLinkMotorRotationAngle>(); break;
        case 1: m = chrono_types::make_shared<ChLinkMotorRotationSpeed>(); break;
        case 2: m = chrono_types::make_shared<ChLinkMotorRotationTorque>(); break;
        default: throw std::runtime_error("unknown rotation motor mode");
    }
    m->SetSpindleConstraint(guide == 1 ? ChLinkMotorRotation::SpindleConstraint::CYLINDRICAL
                            : guide == 2 ? ChLinkMotorRotation::SpindleConstraint::FREE
                                         : ChLinkMotorRotation::SpindleConstraint::REVOLUTE);
    auto fa = s->Frame(ka, ia), fb = s->Frame(kb, ib);
    m->Initialize(fa, fb, ChFrame<>(V(pos), QuatZ(V(axis))));
    m->SetMotorFunction(s->Fn(fn, 0.0));
    if (Immovable(fa, fb))
        return s->AddItem(ItemKind::MotorRot, mode, nullptr);  // between two fixed parts: nothing to drive
    s->sys.Add(m);
    return s->AddItem(ItemKind::MotorRot, mode, m);
    OMP_CATCH(-1)
}

int omp_motor_lin_add(OmpSys* s, int mode, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                      int fn, int guide) {
    OMP_TRY
    std::shared_ptr<ChLinkMotorLinear> m;
    switch (mode) {
        case 0: m = chrono_types::make_shared<ChLinkMotorLinearPosition>(); break;
        case 1: m = chrono_types::make_shared<ChLinkMotorLinearSpeed>(); break;
        case 2: m = chrono_types::make_shared<ChLinkMotorLinearForce>(); break;
        default: throw std::runtime_error("unknown linear motor mode");
    }
    m->SetGuideConstraint(guide == 1 ? ChLinkMotorLinear::GuideConstraint::FREE : ChLinkMotorLinear::GuideConstraint::PRISMATIC);
    // ChLinkMotorLinear moves along Z of the link frame (Chrono ≥ 9; it was X before): Z = axis
    auto fa = s->Frame(ka, ia), fb = s->Frame(kb, ib);
    m->Initialize(fa, fb, ChFrame<>(V(pos), QuatZ(V(axis))));
    m->SetMotorFunction(s->Fn(fn, 0.0));
    if (Immovable(fa, fb))
        return s->AddItem(ItemKind::MotorLin, mode, nullptr);
    s->sys.Add(m);
    return s->AddItem(ItemKind::MotorLin, mode, m);
    OMP_CATCH(-1)
}

int omp_hydraulic_add(OmpSys* s, int ia, int ib, const double pa[3], const double pb[3], int fn_input,
                      const double p[9]) {
    OMP_TRY
    auto a = chrono_types::make_shared<ChHydraulicActuator2>();
    auto fin = s->Fn(fn_input, 0.0);
    a->SetInputFunction(fin);
    a->SetPressures(p[0], p[1]);
    // p[7], p[8]: piston and rod diameters (0: Chrono's 80 / 35 mm)
    if (p[7] > 0 && p[8] >= 0 && p[8] < p[7])
        a->Cylinder().SetDimensions(p[7], p[8]);
    a->Cylinder().SetInitialChamberLengths(p[2], p[3]);
    double p1 = p[4];
    if (p[6] != 0) {
        // initial load F0: piston-side pressure for p1·A1 − p2·A2 = F0 (ChHydraulicActuator2::SetInitialLoad
        // does not compute consistent pressures: its solve is a TODO in Chrono)
        const auto& A = a->Cylinder().GetAreas();
        p1 = (p[6] + p[5] * A(1)) / A(0);
    }
    a->Cylinder().SetInitialChamberPressures(p1, p[5]);
    a->DirectionalValve().SetInitialSpoolPosition(0);
    a->Initialize(s->Body(ia), s->Body(ib), false, V(pa), V(pb));
    s->sys.Add(a);
    int id = s->AddItem(ItemKind::Hydraulic, 0, a);
    s->items[id].fn = fin;
    return id;
    OMP_CATCH(-1)
}

int omp_support_add(OmpSys* s, int kind, int id, const double mask[6]) {
    OMP_TRY
    auto f = s->Frame(kind, id);
    auto l = chrono_types::make_shared<ChLinkMateGeneric>(mask[0] > 0.5, mask[1] > 0.5, mask[2] > 0.5, mask[3] > 0.5, mask[4] > 0.5, mask[5] > 0.5);
    // world-aligned frame: the DOF mask (Fix X … Fix rotation Z) refers to the absolute axes, as for
    // FE node supports (ChLinkNodeFrameGeneric)
    ChFrame<> fr(f->GetPos(), QUNIT);
    l->Initialize(f, s->Ground(), fr);
    if (Immovable(f, s->Ground()))
        return s->AddItem(ItemKind::Joint, 30, nullptr);  // a support on a fixed part: nothing to hold
    s->sys.Add(l);
    // subtype 30: the reaction is reported on the supported part (force of the support on it), as
    // for FE node supports, not on the ground
    return s->AddItem(ItemKind::Joint, 30, l);
    OMP_CATCH(-1)
}

int omp_node_support_add(OmpSys* s, int node, const double mask[3]) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[node]);
    if (!nx)
        throw std::runtime_error("partial supports need translational nodes");
    auto l = chrono_types::make_shared<ChLinkNodeFrameGeneric>(mask[0] > 0.5, mask[1] > 0.5, mask[2] > 0.5);
    l->Initialize(nx, s->Ground());
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 2, l);
    OMP_CATCH(-1)
}

int omp_motion_add(OmpSys* s, int body, int fx, int fy, int fz, const double axis[3], int fa) {
    OMP_TRY
    auto b = s->Body(body);
    auto l = chrono_types::make_shared<ChLinkMotionImposed>();
    // world-aligned frame at the body: the imposed displacements and the rotation axis are absolute
    // (ChLinkMotionImposed imposes them in frame 2 coordinates)
    l->Initialize(b, s->Ground(), ChFrame<>(b->GetPos(), QUNIT));
    auto pf = chrono_types::make_shared<ChFunctionPositionXYZFunctions>();
    pf->SetFunctionX(s->Fn(fx, 0.0));
    pf->SetFunctionY(s->Fn(fy, 0.0));
    pf->SetFunctionZ(s->Fn(fz, 0.0));
    l->SetPositionFunction(pf);
    auto rf = chrono_types::make_shared<ChFunctionRotationAxis>();
    rf->SetFunctionAngle(s->Fn(fa, 0.0));
    rf->SetAxis(V(axis).GetNormalized());
    l->SetRotationFunction(rf);
    if (Immovable(b, s->Ground()))
        return s->AddItem(ItemKind::Joint, 21, nullptr);  // imposed motion of a fixed part: nothing to move
    s->sys.Add(l);
    return s->AddItem(ItemKind::Joint, 21, l);
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- shafts

int omp_shaft_add(OmpSys* s, double inertia, double pos0, double speed0, int fixed) {
    OMP_TRY
    auto sh = chrono_types::make_shared<ChShaft>();
    sh->SetInertia(inertia > 0 ? inertia : 1.0);
    sh->SetPos(pos0);
    sh->SetPosDt(speed0);
    sh->SetFixed(fixed != 0);
    s->sys.AddShaft(sh);
    s->shafts.push_back(sh);
    return (int)s->shafts.size() - 1;
    OMP_CATCH(-1)
}

void omp_shaft_get(OmpSys* s, int shaft, double out[3]) {
    std::fill(out, out + 3, 0.0);
    if (!s)
        return;
    try {
        auto sh = s->Shaft(shaft);
        out[0] = sh->GetPos();
        out[1] = sh->GetPosDt();
        out[2] = sh->GetPosDt2();
    } catch (const std::exception& e) {
        s->err = e.what();  // no exception may cross the C interface; the outputs stay 0
    } catch (...) {
        s->err = "unknown error in omp_shaft_get";
    }
}

int omp_shaft_couple_add(OmpSys* s, int type, int s1, int s2, int s3, const double* p, int np, int fn1, int fn2) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    std::shared_ptr<ChPhysicsItem> obj;
    switch (type) {
        case 0: {
            auto sa = s->Shaft(s1), sb = s->Shaft(s2);
            if (s->solver_kind >= 2 && s->solver_kind <= 4) {
                // iterative rigid-system VI solvers cannot take stiffness blocks: explicit spring torque
                auto c = chrono_types::make_shared<PhasedTorsionSpring>();
                c->Initialize(sa, sb);
                c->SetTorsionalStiffness(P(0));
                c->SetTorsionalDamping(P(1));
                c->phase = P(2);
                s->sys.Add(c);
                int id = s->AddItem(ItemKind::ShaftCouple, 0, c);
                s->items[id].sa = sa;
                s->items[id].sb = sb;
                s->items[id].k = P(0);
                s->items[id].c = P(1);
                s->items[id].phase = P(2);
                return id;
            }
            // ChShaftsTorsionSpringDamper is a ChLoad with a stiffness Jacobian, so it is seen by
            // implicit integrators and by Chrono::Modal.
            auto c = chrono_types::make_shared<ChShaftsTorsionSpringDamper>(sa, sb, P(0), P(1));
            c->SetRestPhase(P(2));
            s->Loads()->Add(c);
            int id = s->AddItem(ItemKind::ShaftCouple, 0, nullptr);
            s->items[id].load = c;
            s->items[id].sa = sa;
            s->items[id].sb = sb;
            s->items[id].k = P(0);
            s->items[id].c = P(1);
            s->items[id].phase = P(2);
            return id;
        }
        case 1: {
            auto c = chrono_types::make_shared<ChShaftsGear>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetTransmissionRatio(P(0, 1.0));
            obj = c;
            break;
        }
        case 2: {
            auto c = chrono_types::make_shared<ChShaftsClutch>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetTorqueLimit(P(0, 100.0));
            auto f = s->Fn(fn1, 1.0);
            c->SetModulation(f->GetVal(0));
            s->prestep.push_back([c, f](double t) { c->SetModulation(f->GetVal(t)); });
            obj = c;
            break;
        }
        case 3: {
            auto c = chrono_types::make_shared<ChShaftsMotorSpeed>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetSpeedFunction(s->Fn(fn1, 0.0));
            obj = c;
            break;
        }
        case 4: {
            auto c = chrono_types::make_shared<ChShaftsMotorPosition>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetPositionFunction(s->Fn(fn1, 0.0));
            obj = c;
            break;
        }
        case 5: {
            auto c = chrono_types::make_shared<ChShaftsMotorLoad>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetLoadFunction(s->Fn(fn1, 0.0));
            obj = c;
            break;
        }
        case 6: {
            auto c = chrono_types::make_shared<ChShaftsThermalEngine>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetTorqueCurve(s->Fn(fn1, 0.0));
            auto f = s->Fn(fn2, 1.0);
            c->SetThrottle(f->GetVal(0));
            s->prestep.push_back([c, f](double t) { c->SetThrottle(f->GetVal(t)); });
            obj = c;
            break;
        }
        case 7: {
            auto c = chrono_types::make_shared<ChShaftsPlanetary>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2), s->Shaft(s3));
            c->SetTransmissionRatioOrdinary(P(0, -2.0));
            obj = c;
            break;
        }
        case 8: {
            auto c = chrono_types::make_shared<ChShaftsTorqueConverter>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2), s->Shaft(s3));
            c->SetCurveCapacityFactor(s->Fn(fn1, 10.0));
            c->SetCurveTorqueRatio(s->Fn(fn2, 1.0));
            obj = c;
            break;
        }
        case 9: {
            auto sa = s->Shaft(s1), sb = s->Shaft(s2);
            auto c = chrono_types::make_shared<ChShaftsElasticGear>(sa, sb, P(3, 1e8), P(4, 1e3), P(0, 0.05), P(0, 0.05) / std::max(P(1, 0.1), 1e-12));
            c->SetTransmissionRatioFromRadii(P(0, 0.05), P(1, 0.1), P(2) > 0.5);
            s->Loads()->Add(c);
            int id = s->AddItem(ItemKind::ShaftCouple, 9, nullptr);
            s->items[id].load = c;
            s->items[id].sa = sa;
            s->items[id].sb = sb;
            return id;
        }
        case 10: {
            auto c = chrono_types::make_shared<ChShaftsFreewheel>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            if (P(0) > 0.5)
                c->SetRatchetingModeTeeth((int)P(1, 24));
            else
                c->SetJammingMode();
            if (P(2) > 0.5)
                c->SetFreeBackward();
            else
                c->SetFreeForward();
            obj = c;
            break;
        }
        case 11: {
            // torque on s1, reaction on s2 (the caller passes the ground shaft)
            auto c = chrono_types::make_shared<ChShaftsAppliedTorque>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            auto f = s->Fn(fn1, 0.0);
            c->SetTorque(f->GetVal(0));
            s->prestep.push_back([c, f](double t) { c->SetTorque(f->GetVal(t)); });
            obj = c;
            break;
        }
        case 12: {
            // torque on s1 (reaction on s2) set from outside between steps (omp_shaft_torque_set):
            // electric motors of the circuit co-simulation
            auto c = chrono_types::make_shared<ChShaftsAppliedTorque>();
            c->Initialize(s->Shaft(s1), s->Shaft(s2));
            c->SetTorque(0.0);
            obj = c;
            break;
        }
        default:
            throw std::runtime_error("unknown shaft coupling type");
    }
    s->sys.Add(obj);
    return s->AddItem(ItemKind::ShaftCouple, type, obj);
    OMP_CATCH(-1)
}

void omp_shaft_torque_set(OmpSys* s, int item, double torque) {
    if (item < 0 || item >= (int)s->items.size())
        return;
    if (auto c = std::dynamic_pointer_cast<ChShaftsAppliedTorque>(s->items[item].obj))
        c->SetTorque(torque);
}

int omp_shaft_body_add(OmpSys* s, int type, int shaft, int body, const double dir[3], const double pos[3]) {
    OMP_TRY
    std::shared_ptr<ChPhysicsItem> obj;
    if (type == 0) {
        auto c = chrono_types::make_shared<ChShaftBodyRotation>();
        c->Initialize(s->Shaft(shaft), s->Body(body), V(dir));
        obj = c;
    } else {
        auto c = chrono_types::make_shared<ChShaftBodyTranslation>();
        c->Initialize(s->Shaft(shaft), s->Body(body), V(dir), V(pos));
        obj = c;
    }
    s->sys.Add(obj);
    return s->AddItem(ItemKind::ShaftBody, type, obj);
    OMP_CATCH(-1)
}

int omp_shaft_gearbox_add(OmpSys* s, int type, int s1, int s2, int body, double ratio, const double dir1[3],
                          const double dir2[3]) {
    OMP_TRY
    std::shared_ptr<ChPhysicsItem> obj;
    ChVector3d d1 = V(dir1), d2 = V(dir2);
    if (type == 0) {
        auto g = chrono_types::make_shared<ChShaftsGearbox>();
        g->Initialize(s->Shaft(s1), s->Shaft(s2), s->Body(body), d1);
        g->SetTransmissionRatio(ratio);
        obj = g;
    } else {
        auto g = chrono_types::make_shared<ChShaftsGearboxAngled>();
        g->Initialize(s->Shaft(s1), s->Shaft(s2), s->Body(body), d1, d2);
        g->SetTransmissionRatio(ratio);
        obj = g;
    }
    s->sys.Add(obj);
    return s->AddItem(ItemKind::Gearbox, type, obj);
    OMP_CATCH(-1)
}

int omp_item_get(OmpSys* s, int item, double* out, int max) {
    if (item < 0 || item >= (int)s->items.size())
        return 0;
    std::vector<double> v;
    auto& it = s->items[item];
    try {
        switch (it.kind) {
            case ItemKind::Joint:
            case ItemKind::NodeLink:
            case ItemKind::Coupling3d: {
                auto l = std::dynamic_pointer_cast<ChLinkBase>(it.obj);
                if (l) {
                    auto w = l->GetReaction2();
                    auto F = l->GetFrame2Abs();
                    auto f = F.TransformDirectionLocalToParent(w.force);
                    auto t = F.TransformDirectionLocalToParent(w.torque);
                    if (it.subtype == 30 || (it.kind == ItemKind::NodeLink && it.subtype == 2)) {
                        // supports (frames and partial supports of FE nodes): the wrench on the supported part
                        // (body / node, link frame 1)
                        auto w1 = l->GetReaction1();
                        auto F1 = l->GetFrame1Abs();
                        f = F1.TransformDirectionLocalToParent(w1.force);
                        t = F1.TransformDirectionLocalToParent(w1.torque);
                    }
                    v = {f.x(), f.y(), f.z(), t.x(), t.y(), t.z()};
                    if (auto d = std::dynamic_pointer_cast<ChLinkDistance>(it.obj))
                        v.push_back(d->GetCurrentDistance());
                    // relative displacement / rotation in the joint frame
                    auto rel = l->GetFrame1Abs().GetPos() - F.GetPos();
                    auto rl = F.TransformDirectionParentToLocal(rel);
                    if (!std::dynamic_pointer_cast<ChLinkDistance>(it.obj))
                        v.push_back(0);
                    v.push_back(rl.x());
                    v.push_back(rl.y());
                    v.push_back(rl.z());
                    auto q = F.GetRot().GetConjugate() * l->GetFrame1Abs().GetRot();
                    auto rv = q.GetRotVec();
                    v.push_back(rv.x());
                    v.push_back(rv.y());
                    v.push_back(rv.z());
                    // position-level constraint violation (norm of the constraint residual)
                    auto cv = l->GetConstraintViolation();
                    v.push_back(cv.size() > 0 ? cv.norm() : 0.0);
                } else if (it.kind == ItemKind::Joint) {
                    // a joint between two fixed parts was not created (Immovable): no load, no relative motion
                    v.assign(14, 0.0);
                }
                break;
            }
            case ItemKind::Bushing: {
                auto b = std::dynamic_pointer_cast<ChLoadBodyBody>(it.load);
                if (b) {
                    // force / torque on B, in the bushing frame on B
                    // (last wrench of the base class: spherical and plastic bushings leave the torque at zero)
                    ChVector3d f = b->GetForce(), t = b->GetTorque();
                    v = {f.x(), f.y(), f.z(), t.x(), t.y(), t.z()};
                }
                break;
            }
            case ItemKind::BodyLaw: {
                auto l = std::dynamic_pointer_cast<OmpLoadBodyBodyLaw>(it.load);
                if (l) {
                    double in[13];
                    l->CurrentInput(in);
                    v.assign(l->ndiag, 0.0);
                    if (l->ndiag > 0)
                        l->law(l->ctx.get(), 1, in, v.data(), l->ndiag);
                }
                break;
            }
            case ItemKind::Tsda: {
                auto l = std::static_pointer_cast<ChLinkTSDA>(it.obj);
                v = {l->GetLength(), l->GetVelocity(), l->GetForce(), l->GetLength() - l->GetRestLength()};
                break;
            }
            case ItemKind::Rsda: {
                auto l = std::static_pointer_cast<ChLinkRSDA>(it.obj);
                v = {l->GetAngle(), l->GetVelocity(), l->GetTorque()};
                break;
            }
            case ItemKind::MotorRot: {
                auto m = std::static_pointer_cast<ChLinkMotorRotation>(it.obj);
                if (!m) {
                    v.assign(5, 0.0);
                    break;
                }
                v = {m->GetMotorAngle(), m->GetMotorAngleDt(), m->GetMotorTorque(), m->GetMotorTorque() * m->GetMotorAngleDt(),
                     m->GetMotorAngleDt2()};
                break;
            }
            case ItemKind::MotorLin: {
                auto m = std::static_pointer_cast<ChLinkMotorLinear>(it.obj);
                if (!m) {
                    v.assign(5, 0.0);
                    break;
                }
                v = {m->GetMotorPos(), m->GetMotorPosDt(), m->GetMotorForce(), m->GetMotorForce() * m->GetMotorPosDt(),
                     m->GetMotorPosDt2()};
                break;
            }
            case ItemKind::Hydraulic: {
                auto a = std::static_pointer_cast<ChHydraulicActuator2>(it.obj);
                auto pr = a->GetCylinderPressures();
                v = {a->GetActuatorForce(), pr[0], pr[1], a->GetValvePosition(), it.fn ? it.fn->GetVal(s->sys.GetChTime()) : 0.0};
                break;
            }
            case ItemKind::ShaftCouple: {
                switch (it.subtype) {
                    case 0: {
                        double rel = it.sa->GetPos() - it.sb->GetPos() - it.phase;
                        double reld = it.sa->GetPosDt() - it.sb->GetPosDt();
                        v = {it.k * rel + it.c * reld, rel, reld, 0.5 * it.k * rel * rel};
                        break;
                    }
                    case 1: {
                        auto c = std::static_pointer_cast<ChShaftsGear>(it.obj);
                        v = {c->GetReaction1(), c->GetReaction2()};
                        break;
                    }
                    case 2: {
                        auto c = std::static_pointer_cast<ChShaftsClutch>(it.obj);
                        v = {c->GetReaction1(), c->GetSlippageDt(), c->GetModulation(), std::abs(c->GetReaction1() * c->GetSlippageDt())};
                        break;
                    }
                    case 3:
                    case 4:
                    case 5: {
                        auto c = std::static_pointer_cast<ChShaftsMotor>(it.obj);
                        v = {c->GetMotorLoad(), c->GetMotorPos(), c->GetMotorPosDt(), c->GetMotorLoad() * c->GetMotorPosDt()};
                        break;
                    }
                    case 6: {
                        auto c = std::static_pointer_cast<ChShaftsThermalEngine>(it.obj);
                        double w = c->GetRelativePosDt();
                        v = {c->GetReaction1(), w, c->GetThrottle(), c->GetReaction1() * w};
                        break;
                    }
                    case 7: {
                        auto c = std::static_pointer_cast<ChShaftsPlanetary>(it.obj);
                        v = {c->GetReaction1(), c->GetReaction2(), c->GetTorqueReactionOn3()};
                        break;
                    }
                    case 8: {
                        auto c = std::static_pointer_cast<ChShaftsTorqueConverter>(it.obj);
                        v = {c->GetTorqueReactionOnInput(), c->GetTorqueReactionOnOutput(), c->GetSpeedRatio()};
                        break;
                    }
                    case 9: {
                        auto c = std::static_pointer_cast<ChShaftsElasticGear>(it.load);
                        v = {c->GetContactForce(), it.sa->GetPosDt(), it.sb->GetPosDt()};
                        break;
                    }
                    case 10: {
                        auto c = std::static_pointer_cast<ChShaftsFreewheel>(it.obj);
                        v = {c->GetReaction1(), c->GetRelativePosDt()};
                        break;
                    }
                    case 11:
                    case 12: {
                        auto c = std::static_pointer_cast<ChShaftsAppliedTorque>(it.obj);
                        v = {c->GetTorque()};
                        break;
                    }
                }
                break;
            }
            case ItemKind::ShaftBody: {
                if (it.subtype == 0)
                    v = {std::static_pointer_cast<ChShaftBodyRotation>(it.obj)->GetTorqueReactionOnShaft()};
                else
                    v = {std::static_pointer_cast<ChShaftBodyTranslation>(it.obj)->GetForceReactionOnShaft()};
                break;
            }
            case ItemKind::Gearbox: {
                if (it.subtype == 0) {
                    auto g = std::static_pointer_cast<ChShaftsGearbox>(it.obj);
                    auto t = g->GetTorqueReactionOnBody();
                    v = {g->GetReaction1(), g->GetReaction2(), t.x(), t.y(), t.z()};
                } else {
                    auto g = std::static_pointer_cast<ChShaftsGearboxAngled>(it.obj);
                    auto t = g->GetTorqueReactionOnBody();
                    v = {g->GetReaction1(), g->GetReaction2(), t.x(), t.y(), t.z()};
                }
                break;
            }
        }
    } catch (...) {
    }
    int n = std::min((int)v.size(), max);
    for (int i = 0; i < n; i++)
        out[i] = v[i];
    return n;
}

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
    sec->SetRayleighDampingAlpha(mat[6]);
    sec->SetRayleighDampingBeta(mat[7]);
    ChVector3d pa = V(a), pb = V(b);
    auto m = GetMesh(s, mesh);
    ChBuilderBeamEuler builder;
    builder.BuildBeam(m, sec, std::max(nel, 1), pa, pb, BeamYDir(pb - pa, V(ydir)));
    *first_node = (int)s->nodes.size();
    for (auto& n : builder.GetLastBeamNodes())
        s->nodes.push_back(n);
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
        s->nodes.push_back(n);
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
            s->nodes.push_back(n);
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

// Shell material helpers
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
    auto add_node = [&](std::shared_ptr<ChNodeFEAbase> n, int i) {
        if (boundary && boundary[i])
            bmesh->AddNode(n);
        else
            m->AddNode(n);
        s->nodes.push_back(n);
    };
    *first_node = (int)s->nodes.size();
    FePart part;
    part.code = code;
    part.mesh = m;
    auto C = [&](int e, int k) { return conn[e * npe + k]; };
    if (code <= 8) {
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
        if (code == 1) {
            // IGA: one B-spline through the polyline control points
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
                s->nodes.push_back(n);
            for (auto& e : builder.GetLastBeamElements())
                part.elems.push_back(e);
            s->parts.push_back(part);
            *part_id = (int)s->parts.size() - 1;
            return (int)builder.GetLastBeamNodes().size();
        }
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        for (int i = 0; i < nnodes; i++) {
            ChVector3d t = D(i);
            switch (code) {
                case 0:
                case 2:
                case 3: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, BeamYDir(t, ydir));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(P(i), R));
                    break;
                }
                case 4: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, BeamYDir(t, ydir));
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), R.GetAxisX(), R.GetAxisY(), R.GetAxisZ());
                    break;
                }
                case 5: {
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
            add_node(nd[i], i);
        }
        std::shared_ptr<ChBeamSectionEuler> esec;
        std::shared_ptr<ChBeamSectionTaperedTimoshenkoAdvancedGeneric> tsec;
        std::shared_ptr<ChBeamSectionTaperedTimoshenkoAdvancedGenericFPM> fsec;
        std::shared_ptr<ChMaterialBeamANCF> amat;
        std::shared_ptr<ChBeamSectionCableANCF> csec;
        if (code == 0) {
            if (M(20) > 0.5) {
                // Rayleigh beam: Euler-Bernoulli with the rotary inertia of the section
                if (circ)
                    esec = chrono_types::make_shared<ChBeamSectionRayleighEasyCircular>(wy, E, G, rho);
                else
                    esec = chrono_types::make_shared<ChBeamSectionRayleighEasyRectangular>(wy, wz, E, G, rho);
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
            }
            esec->SetRayleighDampingAlpha(alpha);
            esec->SetRayleighDampingBeta(beta);
        } else if (code == 2) {
            DampingCoefficients dc;
            dc.bt = dc.bx = dc.by = dc.bz = beta;
            dc.alpha = alpha;
            double k = circ ? 0.9 : 5.0 / 6.0;
            auto sec = chrono_types::make_shared<ChBeamSectionTimoshenkoAdvancedGeneric>(E * A, G * Jt,E * Iy, E * Iz, k * G * A, k * G * A, dc, 0, 0, 0, 0, 0,
                                                                                       rho * A, rho * Iy, rho * Iz, 0, 0, 0, 0);
            tsec = chrono_types::make_shared<ChBeamSectionTaperedTimoshenkoAdvancedGeneric>();
            tsec->SetSectionA(sec);
            tsec->SetSectionB(sec);
        } else if (code == 3) {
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
        } else if (code == 4 || code == 5) {
            double k1 = 10 * (1 + nu) / (12 + 11 * nu);
            amat = chrono_types::make_shared<ChMaterialBeamANCF>(rho, E, nu, k1, k1);
        } else if (code == 6) {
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
                case 0: {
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
                case 2:
                case 3: {
                    auto na = std::static_pointer_cast<ChNodeFEAxyzrot>(a), nb = std::static_pointer_cast<ChNodeFEAxyzrot>(b);
                    ChMatrix33<> mrot;
                    ChVector3d ax = nb->Frame().GetPos() - na->Frame().GetPos();
                    mrot.SetFromAxisX(ax, BeamYDir(ax, ydir));
                    ChQuaterniond er = mrot.GetQuaternion();
                    if (code == 2) {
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
                case 4: {
                    auto x = chrono_types::make_shared<ChElementBeamANCF_3243>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDDD>(a), std::static_pointer_cast<ChNodeFEAxyzDDD>(b));
                    x->SetDimensions(L, ty, tz);
                    x->SetMaterial(amat);
                    x->SetAlphaDamp(damping);
                    el = x;
                    break;
                }
                case 5: {
                    auto c = nd[C(e, 2)];
                    auto x = chrono_types::make_shared<ChElementBeamANCF_3333>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDD>(a), std::static_pointer_cast<ChNodeFEAxyzDD>(b), std::static_pointer_cast<ChNodeFEAxyzDD>(c));
                    x->SetDimensions(L, ty, tz);
                    x->SetMaterial(amat);
                    x->SetAlphaDamp(damping);
                    el = x;
                    break;
                }
                case 6: {
                    auto x = chrono_types::make_shared<ChElementCableANCF>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzD>(a), std::static_pointer_cast<ChNodeFEAxyzD>(b));
                    x->SetSection(csec);
                    el = x;
                    break;
                }
                case 7: {
                    auto x = chrono_types::make_shared<ChElementBar>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyz>(a), std::static_pointer_cast<ChNodeFEAxyz>(b));
                    x->SetArea(CH_PI * dia * dia / 4);
                    x->SetYoungModulus(E);
                    x->SetDensity(rho);
                    x->SetRayleighDamping(beta);
                    el = x;
                    break;
                }
                case 8: {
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
    } else if (code >= 20 && code <= 24) {
        // ---------------------------------------------------------------- shells
        double t = M(0), rho = M(10), damp = M(11), fiber = M(12) * CH_DEG_TO_RAD;
        bool ortho = M(1) > 0.5;
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        for (int i = 0; i < nnodes; i++) {
            ChVector3d n = D(i);
            switch (code) {
                case 20: {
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
                case 22: {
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
            add_node(nd[i], i);
        }
        std::shared_ptr<ChMaterialShellReissner> rmat;
        std::shared_ptr<ChMaterialShellANCF> amat;
        std::shared_ptr<ChMaterialShellKirchhoff> kmat;
        if (code == 20)
            rmat = ReissnerMat(mat);
        else if (code == 24) {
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
            if (code >= 21 && code <= 23) {
                dx = 0.5 * ((P(C(e, 1)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 3 % npe))).Length());
                dy = npe >= 4 ? 0.5 * ((P(C(e, 3)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 1))).Length()) : dx;
            }
            switch (code) {
                case 20: {
                    auto x = chrono_types::make_shared<ChElementShellReissner4>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzrot>(q(0)), std::static_pointer_cast<ChNodeFEAxyzrot>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzrot>(q(2)), std::static_pointer_cast<ChNodeFEAxyzrot>(q(3)));
                    x->AddLayer(t, fiber, rmat);
                    el = x;
                    break;
                }
                case 21: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3423>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzD>(q(0)), std::static_pointer_cast<ChNodeFEAxyzD>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzD>(q(2)), std::static_pointer_cast<ChNodeFEAxyzD>(q(3)));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case 22: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3443>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDDD>(q(0)), std::static_pointer_cast<ChNodeFEAxyzDDD>(q(1)),
                                std::static_pointer_cast<ChNodeFEAxyzDDD>(q(2)), std::static_pointer_cast<ChNodeFEAxyzDDD>(q(3)));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case 23: {
                    auto x = chrono_types::make_shared<ChElementShellANCF_3833>();
                    auto g = [&](int k) { return std::static_pointer_cast<ChNodeFEAxyzDD>(q(k)); };
                    x->SetNodes(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                    x->SetDimensions(dx, dy);
                    x->AddLayer(t, fiber, amat);
                    x->SetAlphaDamp(damp);
                    el = x;
                    break;
                }
                case 24: {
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
    } else if (code >= 40 && code <= 47) {
        // ---------------------------------------------------------------- solids
        // ANCF 3843: the nodal gradients are the position gradients dr/dX, dr/dY, dr/dZ with respect to the
        // element's own reference axes (X from node 0 to 1, Y from 0 to 3, Z from 0 to 4; the shape functions
        // scale them by the element lengths). They define the reference configuration, so for a brick that is
        // not aligned with the global axes they are its edge directions: at a corner of a trilinear hexahedron
        // dr/dxi is exactly the edge vector to the neighbour corner, hence dr/dX = (P_hi - P_lo) / length.
        // A node shared by several elements gets the mean over them (exact for a conforming brick mesh).
        std::vector<std::array<ChVector3d, 3>> slope;
        if (code == 46) {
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
        for (int i = 0; i < nnodes; i++) {
            if (code == 46)
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), slope[i][0], slope[i][1], slope[i][2]);
            else if (code == 47) {
                auto np = chrono_types::make_shared<ChNodeFEAxyzP>(P(i));
                np->SetFieldVal(M(5, 0));
                nd[i] = np;
            } else
                nd[i] = chrono_types::make_shared<ChNodeFEAxyz>(P(i));
            add_node(nd[i], i);
        }
        auto cmat = chrono_types::make_shared<ChContinuumElastic>(M(0), M(1), M(2));
        cmat->SetRayleighDampingBeta(M(3));
        cmat->SetRayleighDampingAlpha(M(9, 0.0));
        auto hmat = chrono_types::make_shared<ChMaterialHexaANCF>(M(2), M(0), M(1));
        std::shared_ptr<ChContinuumPoisson3D> pmat;
        if (code == 47) {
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
                case 40: {
                    auto x = chrono_types::make_shared<ChElementTetraCorot_4>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case 41: {
                    auto x = chrono_types::make_shared<ChElementTetraCorot_10>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7), X(e, 8), X(e, 9));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case 42: {
                    auto x = chrono_types::make_shared<ChElementHexaCorot_8>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case 43: {
                    auto x = chrono_types::make_shared<ChElementHexaCorot_20>();
                    x->SetNodes(X(e, 0), X(e, 1), X(e, 2), X(e, 3), X(e, 4), X(e, 5), X(e, 6), X(e, 7), X(e, 8), X(e, 9), X(e, 10), X(e, 11), X(e, 12), X(e, 13),
                                X(e, 14), X(e, 15), X(e, 16), X(e, 17), X(e, 18), X(e, 19));
                    x->SetMaterial(cmat);
                    el = x;
                    break;
                }
                case 44:
                case 45: {
                    ChVector3d dims((P(C(e, 1)) - P(C(e, 0))).Length(), (P(C(e, 3)) - P(C(e, 0))).Length(), (P(C(e, 4)) - P(C(e, 0))).Length());
                    if (code == 44) {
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
                case 46: {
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
                case 47: {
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

// stress tensor(s) of one element (up to 8): corotational solids at their centre; BST shells (top and
// bottom surfaces) and Reissner shells (top and bottom at each integration point) as plane stress
// from the membrane forces n and bending moments m per unit length
// evaluates the internal forces of an element at the current state, which refreshes the stresses some
// elements cache (BST, Reissner shells, IGA beams): after a static solve the last evaluation was before
// the final state update
void RefreshInternalForces(const std::shared_ptr<ChElementBase>& e) {
    ChVectorDynamic<> Fi(e->GetNumCoordsPosLevel());  // force vector size (6 per rotational node)
    Fi.setZero();
    e->ComputeInternalForces(Fi);
}

// Linear static analyses (omp_static without nonlinear) solve K(x0)·Δ = f once with the tangent stiffness of the
// state x0 before the solve. The element forces read afterwards at the displaced state x1 are the corotational
// (geometrically nonlinear) ones, which do not balance that linear solution: the reactions are off by about
// rotation × load. While s->lin.on, the read-outs of element forces (reaction monitors, section resultants)
// evaluate `eval` (n values) as the linear force f(x0) + K(x0)·Δ, Δ = x1 − x0, by central difference about x0:
//   out = f(x0) + [f(x0 + ε·Δ) − f(x0 − ε·Δ)] / (2ε).
// Rotational nodes and bodies are interpolated on SO(3) via q0 * exp(e * dtheta), aligned in sign.
// The system is put back to x1 afterwards and the cached element results are refreshed there.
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

double MpElementStressScalar(MpSolid& ms, const std::shared_ptr<ChFieldElement>& el, int what);
static MpSolid& GetMp(OmpSys* s, int id);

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
// before taking section cuts in the undeformed reference frame.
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
    return (int)s->parts.size();
}

// velocity (0-2) and acceleration (3-5) of an FEA node, absolute frame (zeros for scalar nodes)
void omp_node_kin(OmpSys* s, int node, double out[6]) {
    for (int k = 0; k < 6; k++)
        out[k] = 0;
    if (node < 0 || node >= (int)s->nodes.size())
        return;
    auto& nb = s->nodes[node];
    ChVector3d v(0), a(0);
    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        v = nr->GetPosDt();
        a = nr->GetPosDt2();
    } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        v = nx->GetPosDt();
        a = nx->GetPosDt2();
    }
    double r[6] = {v.x(), v.y(), v.z(), a.x(), a.y(), a.z()};
    std::memcpy(out, r, sizeof(r));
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
    return (int)s->nodes.size();
}

void omp_node_get(OmpSys* s, int node, double out[7]) {
    if (node < 0 || node >= (int)s->nodes.size())
        return;
    auto& nb = s->nodes[node];
    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        auto p = nr->GetPos();
        auto q = nr->GetRot();
        double v[7] = {p.x(), p.y(), p.z(), q.e0(), q.e1(), q.e2(), q.e3()};
        std::memcpy(out, v, sizeof(v));
    } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        auto p = nx->GetPos();
        double v[7] = {p.x(), p.y(), p.z(), 1, 0, 0, 0};
        std::memcpy(out, v, sizeof(v));
    } else if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(nb)) {
        auto p = np->GetPos();
        double v[7] = {p.x(), p.y(), p.z(), 1, 0, 0, 0};
        std::memcpy(out, v, sizeof(v));
    }
}

void omp_nodes_pos(OmpSys* s, int first, int count, double* out) {
    for (int i = 0; i < count; i++) {
        double v[7] = {0, 0, 0, 1, 0, 0, 0};
        omp_node_get(s, first + i, v);
        out[3 * i] = v[0];
        out[3 * i + 1] = v[1];
        out[3 * i + 2] = v[2];
    }
}

void omp_nodes_field(OmpSys* s, int first, int count, double* out) {
    for (int i = 0; i < count; i++) {
        int n = first + i;
        out[i] = 0;
        if (n >= 0 && n < (int)s->nodes.size())
            if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(s->nodes[n]))
                out[i] = np->GetFieldVal();
    }
}

void omp_node_fix(OmpSys* s, int node, int fixed) {
    if (node >= 0 && node < (int)s->nodes.size())
        s->nodes[node]->SetFixed(fixed != 0);
}

void omp_node_fix_pos(OmpSys* s, int node) {
    if (node < 0 || node >= (int)s->nodes.size())
        return;
    auto& n = s->nodes[node];
    n->SetFixed(true);
    // ANCF nodes: the position is fixed, the slopes (gradients) stay free (a pin); SetFixed
    // disabled every slope vector of the D / DD / DDD nodes
    if (auto ddd = std::dynamic_pointer_cast<ChNodeFEAxyzDDD>(n))
        ddd->SetSlope3Fixed(false);
    if (auto dd = std::dynamic_pointer_cast<ChNodeFEAxyzDD>(n))
        dd->SetSlope2Fixed(false);
    if (auto d = std::dynamic_pointer_cast<ChNodeFEAxyzD>(n))
        d->SetSlope1Fixed(false);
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
// (only these loads set node torques) are set in the node frame
static void ExtLoadFn(OmpSys* s) {
    if (s->ext_force_fn)
        return;
    s->ext_force_fn = true;
    s->loads_fn.push_back([s](double) {
        for (auto& e : s->ext_force) {
            auto& nb = s->nodes[e.first];
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb))
                nr->SetForce(nr->GetForce() + e.second);
            else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb))
                nx->SetForce(nx->GetForce() + e.second);
        }
        for (auto& e : s->ext_torque)
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[e.first]))
                nr->SetTorque(nr->GetRot().RotateBack(e.second));
    });
}

void omp_nodes_state(OmpSys* s, const int* ids, int n, double* out) {
    for (int i = 0; i < n; i++) {
        double* o = out + 13 * i;
        for (int k = 0; k < 13; k++)
            o[k] = 0;
        o[6] = 1;
        int id = ids[i];
        if (id < 0 || id >= (int)s->nodes.size())
            continue;
        auto& nb = s->nodes[id];
        ChVector3d p, v;
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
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
        } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
            p = nx->GetPos();
            v = nx->GetPosDt();
        } else if (auto np = std::dynamic_pointer_cast<ChNodeFEAxyzP>(nb)) {
            p = np->GetPos();
        }
        o[0] = p.x();
        o[1] = p.y();
        o[2] = p.z();
        o[3] = v.x();
        o[4] = v.y();
        o[5] = v.z();
    }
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

static MpSolid& GetMp(OmpSys* s, int id) {
    if (id < 0 || id >= (int)s->mp.size())
        throw std::runtime_error("invalid multiphysics part id");
    return s->mp[id];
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
    if (solid < 0 || solid >= (int)s->mp.size())
        return 0;
    return (int)s->mp[solid].nodes.size();
}

void omp_mp_nodes_get(OmpSys* s, int solid, double* out) {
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

// ---------------------------------------------------------------------------- output monitors

namespace {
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

// ---------------------------------------------------------------------------- analysis

void omp_set_integrator(OmpSys* s, int type, int max_iters, double abs_tol) {
    if (!s)
        return;
    try {
        if (s->multicore)
            return;  // ChSystemMulticore: its own half-implicit time stepping
        switch (type) {
            case 1: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT); break;
            case 2: s->sys.SetTimestepperType(ChTimestepper::Type::HHT); break;
            case 3: s->sys.SetTimestepperType(ChTimestepper::Type::NEWMARK); break;
            case 4:
            case 5:
            case 6:
                omp_set_explicit_integrator(s, type, 0, 0.0, 0.0);
                return;
            default: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED); break;
        }
        if (auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper())) {
            if (max_iters > 0)
                ti->SetMaxIters(max_iters);
            // one tolerance for states and multipliers: the residual |R| and the multipliers are both forces
            // (N, N·m), so the force-level tolerance of the study applies to both (as in Chrono's default)
            if (abs_tol > 0)
                ti->SetAbsTolerances(abs_tol);
            ti->SetStepControl(false);
        }
        if (auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(s->sys.GetTimestepper())) {
            hht->SetAlpha(-0.2);
        }
        if (auto nw = std::dynamic_pointer_cast<ChTimestepperNewmark>(s->sys.GetTimestepper())) {
            // DAE-safe Newmark parameters (gamma = 0.6, beta = 0.32):
            // - undamped average acceleration (0.5, 0.25) has a defective double eigenvalue -1 on
            //   index-3 algebraic constraints, causing O(n) multiplier and acceleration blow-up;
            // - (0.6, 0.3) still places one index-3 constraint root at z = -1.0 (marginal stability)
            //   and sits slightly below the ODE stability threshold beta >= (gamma + 0.5)^2 / 4 = 0.3025;
            // - (0.6, 0.32) satisfies both strict ODE unconditional stability and strict index-3
            //   constraint contraction (|z| = sqrt((0.5 - gamma + beta) / beta) = 0.829 < 1).
            nw->SetGammaBeta(0.6, 0.32);
        }
        if (auto ast = AdaptState(s)) {
            ast->last_jac_h = 0.0;
            ApplyImplicitAdaptSettings(s, *ast);
        }
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown error in omp_set_integrator";
    }
}

void omp_set_contact(OmpSys* s, int stiff, int model) {
#ifdef OMP_HAVE_MULTICORE
    if (s->multicore) {
        if (s->nsc)
            return;
        auto* st = static_cast<ChSystemMulticore*>(&s->sys)->GetSettings();
        switch (model) {
            case 1: st->solver.contact_force_model = ChSystemSMC::Hooke; break;
            case 2: st->solver.contact_force_model = ChSystemSMC::Flores; break;
            case 3: st->solver.contact_force_model = ChSystemSMC::PlainCoulomb; break;
            default: st->solver.contact_force_model = ChSystemSMC::Hertz; break;
        }
        return;
    }
#endif
    auto smc = dynamic_cast<ChSystemSMC*>(&s->sys);
    if (!smc)
        return;  // NSC: no penalty parameters
    // stiff: contact Jacobians enter the implicit integrator (ChSystemSMC::SetContactStiff)
    smc->SetContactStiff(stiff != 0);
    switch (model) {
        case 1: smc->SetContactForceModel(ChSystemSMC::Hooke); break;
        case 2: smc->SetContactForceModel(ChSystemSMC::Flores); break;
        case 3: smc->SetContactForceModel(ChSystemSMC::PlainCoulomb); break;
        default: smc->SetContactForceModel(ChSystemSMC::Hertz); break;
    }
}

void omp_set_collision_envelope(double envelope, double margin) {
    // global defaults used by every collision model created afterwards; call it after the system is created (its
    // constructor resets them to the defaults of its contact method: SMC envelope 0, NSC 0.03, margin 0.01). Only the
    // values given (> 0) are applied, so that the defaults of the contact method stay otherwise.
    // (the user values also switch off the automatic size-relative margin / envelope of omp_body_add)
    g_user_envelope = envelope > 0;
    g_user_margin = margin > 0;
    if (envelope > 0)
        ChCollisionModel::SetDefaultSuggestedEnvelope(envelope);
    if (margin > 0)
        ChCollisionModel::SetDefaultSuggestedMargin(margin);
}

void omp_get_collision_envelope(double out[2]) {
    out[0] = ChCollisionModel::GetDefaultSuggestedEnvelope();
    out[1] = ChCollisionModel::GetDefaultSuggestedMargin();
}

void omp_set_multicore_envelope(OmpSys* s, double envelope) {
#ifdef OMP_HAVE_MULTICORE
    if (s->multicore)
        static_cast<ChSystemMulticore*>(&s->sys)->GetSettings()->collision.collision_envelope = envelope;
#else
    (void)s;
    (void)envelope;
#endif
}

int omp_solver_available(int kind) {
#if !defined(OMP_HAVE_PARDISOMKL) && !defined(__APPLE__)
    if (kind == 6)
        return 0;
#endif
#ifndef OMP_HAVE_MUMPS
    if (kind == 7)
        return 0;
#endif
    return kind >= 0 && kind <= 7;
}

// ---- the default direct solver (SparseQR in the run setup)
// Rank-revealing sparse QR copes with redundant constraints and with motions a static analysis leaves
// free, but Eigen's SparseQR is a left-looking, non-supernodal factorization: on solid meshes it is two to
// three orders of magnitude slower than a sparse LU / LDLᵀ (10k unknowns: 160 s against 0.04–1 s; 38k:
// not done after 30 min). OmpDirectCore therefore solves [H Cqᵀ; Cq −E] as follows:
// 1. Equilibration: rows and columns are scaled (Ruiz, each with its own factor) until the largest entry of
//    each is close to 1; a symmetric matrix gets equal row and column factors and stays symmetric. Separate
//    factors matter for unsymmetric matrices: with internal states in other units (e.g. the spool position
//    and chamber pressures [Pa] of a hydraulic actuator, dṗ/dU ~ 1e8 against 1 on the diagonal) symmetric
//    scaling cannot balance the large one-sided entries and leaves a condition ~1e10 (reported singular)
//    for a well-posed block-triangular matrix; two-sided scaling brings it to ~10. On the raw matrix Eigen's SparseQR pivot threshold (20·(m+n)·ε·largest column norm) is
//    relative to the stiffest column: with stiff elements (e.g. a 0.2 m steel Euler beam, H ~ 1e12) the
//    unit constraint columns fall below it and supports and joints are silently dropped. One pass of
//    1/√(row max) still leaves the constraint rows at ~1/√H (condition ~1e11 for a steel solid); the
//    iteration brings the condition of the scaled matrix down to that of the model (~1e6).
// 2. Fast factorization of the scaled matrix: Intel oneMKL Pardiso where built, Apple Accelerate (LDLᵀ
//    with threshold partial pivoting for symmetric matrices, else LU or QR), otherwise Eigen SparseLU.
// 3. Singularity test: two steps of inverse iteration estimate ‖A⁻¹‖ (Pardiso perturbs tiny pivots
//    instead of failing, so a failed factorization alone says nothing). A singular matrix (estimate
//    ~1/ε, or a failed factorization) is first tested for redundant constraint rows: a rank-revealing
//    sparse QR of Cqᵀ alone (cheap: Cq is small next to H) finds the dependent rows, which are left out
//    (identity rows, multiplier 0, so the load goes to the equivalent constraints that stay, a
//    deterministic choice), and the reduced matrix is factorized as in 2. Only if it is still singular
//    (motions the constraints leave free) is the whole system factorized by sparse QR, which gives a
//    basic solution, until the sparsity pattern changes.
// 4. Each solution is refined iteratively; its backward error is measured on the whole system. Left-out
//    rows that the solution does not satisfy are contradicting redundant constraints (or no longer
//    redundant ones from an earlier factorization): such systems are solved by QR in the least-squares
//    sense, and the run log says so.

// Eigen's supernodal sparse LU (COLAMD ordering)
class EigenLUFactor : public OmpSparseFactor {
  public:
    virtual bool Factor(const ChSparseMatrix& A, bool analyze) override {
        m_csc = A;
        m_csc.makeCompressed();
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(m_csc);
            m_analyzed = true;
        }
        m_lu.factorize(m_csc);
        return m_lu.info() == Eigen::Success;
    }
    virtual bool Solve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) override {
        x = m_lu.solve(b);
        return m_lu.info() == Eigen::Success;
    }

  private:
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    Eigen::SparseLU<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> m_lu;
    bool m_analyzed = false;
};

#ifdef OMP_HAVE_PARDISOMKL
// Intel oneMKL Pardiso through Eigen (real unsymmetric matrix type 11: METIS ordering, scaling and
// weighted matching, pivots perturbed by 1e-13 instead of failing on singular matrices, up to 2 steps of
// iterative refinement). Each instance has its own Pardiso handle, so separate systems may be solved
// concurrently. The MKL thread count is left as it is.
class PardisoFactor : public OmpSparseFactor {
  public:
    virtual bool Factor(const ChSparseMatrix& A, bool analyze) override {
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(A);
            m_analyzed = m_lu.info() == Eigen::Success;
            if (!m_analyzed)
                return false;
        }
        m_lu.factorize(A);
        return m_lu.info() == Eigen::Success;
    }
    virtual bool Solve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) override {
        x = m_lu.solve(b);
        return m_lu.info() == Eigen::Success;
    }

  private:
    Eigen::PardisoLU<ChSparseMatrix> m_lu;
    bool m_analyzed = false;
};
#endif

// Dependent columns of Ct (one column per constraint row of a Jacobian, one row per variable), by a
// rank-revealing sparse QR. False when there are none, or when that QR would fill in heavily (many
// constraints sharing the same variables, e.g. all nodes of a face tied to one body).
static bool DependentColumns(const Eigen::SparseMatrix<double, Eigen::ColMajor, int>& Ct, std::vector<int>& dep) {
    dep.clear();
    if (Ct.cols() == 0 || Ct.rows() == 0)
        return false;
    std::vector<double> per_row(Ct.rows(), 0.0);
    for (int k = 0; k < Ct.outerSize(); ++k)
        for (Eigen::SparseMatrix<double, Eigen::ColMajor, int>::InnerIterator it(Ct, k); it; ++it)
            per_row[it.row()] += 1;
    double work = 0;
    for (double c : per_row)
        work += c * c;
    if (work > 4e8)
        return false;
    Eigen::SparseQR<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> qr(Ct);
    if (qr.info() != Eigen::Success)
        return false;
    const int rank = (int)qr.rank();
    if (rank >= (int)Ct.cols())
        return false;
    auto& perm = qr.colsPermutation().indices();
    for (int k = rank; k < (int)Ct.cols(); k++)
        dep.push_back(perm(k));
    std::sort(dep.begin(), dep.end());
    return true;
}

// Redundant rows of the constraint block A(row0 .. row0 + m − 1, col0 .. col0 + nv − 1): local row indices,
// ascending. Each row is scaled to a largest entry of 1 first.
static std::vector<int> RedundantConstraintRows(const ChSparseMatrix& A, int row0, int m, int col0, int nv) {
    std::vector<Eigen::Triplet<double>> t;
    for (int k = 0; k < m; k++) {
        double mx = 0;
        for (ChSparseMatrix::InnerIterator it(A, row0 + k); it; ++it)
            if (it.col() >= col0 && it.col() < col0 + nv)
                mx = std::max(mx, std::abs(it.value()));
        for (ChSparseMatrix::InnerIterator it(A, row0 + k); it; ++it)
            if (it.col() >= col0 && it.col() < col0 + nv && it.value() != 0)
                t.emplace_back((int)it.col() - col0, k, it.value() / mx);
    }
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> Ct(nv, m);
    Ct.setFromTriplets(t.begin(), t.end());
    Ct.makeCompressed();
    std::vector<int> dep;
    DependentColumns(Ct, dep);
    return dep;
}

// A without the rows `rows` and the columns `cols` (ascending indices)
static ChSparseMatrix WithoutRowsCols(const ChSparseMatrix& A, const std::vector<int>& rows, const std::vector<int>& cols) {
    std::vector<int> rmap(A.rows(), 0), cmap(A.cols(), 0);
    for (int i : rows)
        rmap[i] = -1;
    for (int j : cols)
        cmap[j] = -1;
    int nr = 0, nc = 0;
    for (auto& r : rmap)
        r = r < 0 ? -1 : nr++;
    for (auto& c : cmap)
        c = c < 0 ? -1 : nc++;
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(A.nonZeros());
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (rmap[it.row()] >= 0 && cmap[it.col()] >= 0)
                t.emplace_back(rmap[it.row()], cmap[it.col()], it.value());
    ChSparseMatrix B(nr, nc);
    B.setFromTriplets(t.begin(), t.end());
    B.makeCompressed();
    return B;
}

class OmpDirectCore {
  public:
    explicit OmpDirectCore(std::string* note = nullptr) : m_note(note) {}

    // A = [H Cqᵀ; Cq −E] with its nvar variables first (nvar < 0: the constraint rows are the trailing rows
    // with a zero diagonal)
    bool Factorize(const ChSparseMatrix& A, int nvar, bool analyze) {
        const long n = (long)A.rows(), nnz = (long)A.nonZeros();
        if (n != m_pattern_n || nnz != m_pattern_nnz)
            m_prescale = false;
        Equilibrate(A, m_prescale);
        m_nvar = nvar;
        m_path = Path::None;
        m_refused = false;
        m_null.resize(0);
        if (n == 0) {
            m_path = Path::Empty;
            return true;
        }
        const bool changed = analyze || n != m_pattern_n || nnz != m_pattern_nnz;
        if (changed) {
            m_qr_only = false;
            m_qr_analyzed = false;
            m_free = false;
            m_drop.clear();
            m_pattern_n = n;
            m_pattern_nnz = nnz;
        }
        m_changed = changed;
        if (m_qr_only)
            return FactorizeQR();
        m_symmetric = Symmetric();
        // redundant constraint rows: looked for at every new sparsity pattern (cheap), and kept for the
        // following factorizations of the same pattern while they stay redundant
        m_drop_reused = !changed && !m_drop.empty();
        if (changed)
            FindRedundant(nvar);
        if (!m_drop.empty() ? TryFast(true) : TryFast(false))
            return true;
        // singular: redundant rows that appeared since (or are no longer the right ones)
        if (m_drop_reused || m_drop.empty()) {
            std::vector<int> old = m_drop;
            m_drop_reused = false;
            if (FindRedundant(nvar) && m_drop != old && TryFast(true))
                return true;
        }
        // the Ruiz balance from A can leave a well-posed saddle point nearly singular (see Equilibrate): retry once
        // with the other starting scaling, which is then kept for the following factorizations of this pattern
        {
            m_prescale = !m_prescale;
            Equilibrate(A, m_prescale);
            m_symmetric = Symmetric();
            m_changed = true;
            m_drop_reused = false;
            FindRedundant(nvar);
            if (!m_drop.empty() ? TryFast(true) : TryFast(false))
                return true;
            m_prescale = false;
        }
        m_drop.clear();
        char buf[200];
        if (m_fast_failed)
            std::snprintf(buf, sizeof buf, "the matrix is singular (the %s factorization failed)", m_fast_name.c_str());
        else
            std::snprintf(buf, sizeof buf, "the matrix is singular (condition estimate %.1e after equilibration)", m_cond);
        std::string why = buf;
        why += m_redundant ? ", also without its redundant constraints: motions the constraints and supports leave free"
                           : ": motions the constraints and supports leave free";
        m_free = true;
        m_warn = true;
        if (n > kQRLimit) {
            // Eigen's sparse QR would run for minutes to hours at this size
            m_refused = true;
            char lim[160];
            std::snprintf(lim, sizeof lim, "; not solved: sparse QR of %ld unknowns would take too long (limit %ld)", n,
                          kQRLimit);
            m_reason = why + lim;
            m_path = Path::None;
            Report();
            return false;
        }
        UseQR(why);
        return FactorizeQR();
    }

    bool Solve(const ChVectorDynamic<double>& rhs, ChVectorDynamic<double>& sol) {
        if (m_path == Path::Empty) {
            sol.resize(0);
            return true;
        }
        // no factorization (it failed or was refused): there is nothing to solve with
        if (m_path == Path::None)
            return false;
        ChVectorDynamic<double> b = m_rscale.cwiseProduct(rhs);
        if (m_path == Path::Fast) {
            const bool red = !m_drop.empty();
            ChVectorDynamic<double> y, dy, r, best;
            double eta = std::numeric_limits<double>::infinity(), eta_kept = eta;
            ChVectorDynamic<double> bf = b;
            if (red)
                for (int i : m_drop)
                    bf(i) = 0;
            if (m_fast->Solve(bf, y) && y.allFinite()) {
                const double bn = b.lpNorm<Eigen::Infinity>();
                for (int it = 0;; it++) {
                    r = b - m_scaled * y;
                    const double den = m_norm * y.lpNorm<Eigen::Infinity>() + bn;
                    double e = den > 0 ? r.lpNorm<Eigen::Infinity>() / den : 0.0;
                    if (red)
                        for (int i : m_drop)
                            r(i) = 0;  // the left-out rows do not take part in the refinement
                    double ek = den > 0 ? r.lpNorm<Eigen::Infinity>() / den : 0.0;
                    if (!(ek < eta_kept))
                        break;  // no further progress (keeps the previous iterate)
                    eta_kept = ek;
                    eta = e;
                    best = y;
                    if (ek < 1e-14 || it == 3 || !m_fast->Solve(r, dy) || !dy.allFinite())
                        break;
                    y += dy;
                }
            }
            m_last_eta = eta;
            if (eta <= kBackwardError) {
                sol = m_cscale.cwiseProduct(best);
                return true;
            }
            // left-out rows from an earlier factorization that are no longer redundant: look again
            if (red && eta_kept <= kBackwardError && m_drop_reused) {
                std::vector<int> old = m_drop;
                m_drop_reused = false;
                if (FindRedundant(m_nvar) && m_drop != old && TryFast(true))
                    return Solve(rhs, sol);
            }
            char buf[200];
            m_warn |= red && eta_kept <= kBackwardError;
            if (red && eta_kept <= kBackwardError)
                std::snprintf(buf, sizeof buf,
                              "redundant constraints contradict each other (residual %.1e of the left-out rows after "
                              "equilibration): least-squares solution",
                              eta);
            else
                std::snprintf(buf, sizeof buf, "the %s solution had a backward error of %.1e", m_fast_name.c_str(), eta);
            if (red) {
                m_n_reduced--;  // not used after all
                m_max_drop = m_n_reduced > 0 ? m_max_drop : 0;
            } else
                m_n_fast--;
            UseQR(buf);
            m_drop.clear();
            if (!FactorizeQR())
                return false;
        }
        ChVectorDynamic<double> y = m_qr.solve(b);
        if (m_qr.info() != Eigen::Success)
            return false;
        sol = m_cscale.cwiseProduct(y);
        return true;
    }

    std::string QRError() const { return m_qr.lastErrorMessage(); }
    // the last factorization found motions the matrix does not resist (free motions)
    bool FreeMotion() const { return m_free; }
    // ... and was not solved: too large for sparse QR
    bool Refused() const { return m_refused; }
    // one such motion in the unknowns of the system (empty when the factorization gave none)
    ChVectorDynamic<double> FreeMotionVector() const {
        if (m_null.size() != m_cscale.size())
            return ChVectorDynamic<double>();
        return m_cscale.cwiseProduct(m_null);
    }

  private:
    enum class Path { None, Empty, Fast, QR };
    static constexpr double kSingular = 1e10;
    static constexpr double kBackwardError = 1e-10;
    // largest singular system (free motions) given to sparse QR: about 1–10 s
    static constexpr long kQRLimit = 6000;

    Path m_path = Path::None;
    Eigen::SparseQR<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_qr;
    std::unique_ptr<OmpSparseFactor> m_engines[2][2];  // [symmetric][reduced]
    std::string m_engine_name[2][2];
    long m_engine_n[2][2] = {{-1, -1}, {-1, -1}}, m_engine_nnz[2][2] = {{-1, -1}, {-1, -1}};
    std::vector<int> m_engine_drop;  // the rows left out at the last analysis of the reduced engines
    int m_nvar = -1;
    OmpSparseFactor* m_fast = nullptr;
    ChVectorDynamic<double> m_rscale, m_cscale;  // row and column equilibration factors
    ChSparseMatrix m_scaled, m_reduced;
    double m_norm = 0, m_cond = 0, m_last_eta = 0;
    bool m_symmetric = false, m_qr_only = false, m_qr_analyzed = false, m_changed = true;
    bool m_fast_failed = false, m_redundant = false, m_drop_reused = false;
    bool m_free = false, m_refused = false, m_warn = false;
    bool m_prescale = false;  // the equilibration of this sparsity pattern starts from the saddle-point prescaling
    ChVectorDynamic<double> m_null;  // scaled free motion found by the singularity test
    long m_pattern_n = -1, m_pattern_nnz = -1;
    std::vector<int> m_drop;  // left-out (redundant) constraint rows, ascending
    long m_n_constraints = 0;
    std::string* m_note;
    std::string m_fast_name, m_reason;
    long m_n_fast = 0, m_n_reduced = 0, m_n_qr = 0, m_max_drop = 0;
    double m_max_cond = 0;

    // Ruiz equilibration: m_scaled = R·A·C with the row and column maxima of m_scaled within [0.5, 1]
    // (R = C for a symmetric A: its row and column maxima are the same numbers)
    // prescale: start from the symmetric saddle-point scaling D·A·D instead of A. Unknowns with a diagonal entry get
    // d_i = 1/√|a_ii|; the others (rigid constraint rows, and unknowns without stiffness or mass, such as a body in a
    // static solve) get, in two rounds, the factor that brings their largest entry towards already scaled unknowns
    // to 1. From A itself, Ruiz stops at a balance where many rigid constraints sharing a few unknowns (one link per
    // node of a face to the same body, RBE2) keep their node entries at ~1/√k against 1 for the shared body: the rows
    // look nearly dependent (steel solid: condition ~1e11 instead of ~1e8).
    void Equilibrate(const ChSparseMatrix& A, bool prescale = false) {
        const int n = (int)A.rows();
        m_rscale.setOnes(n);
        m_cscale.setOnes(n);
        m_scaled = A;
        m_scaled.makeCompressed();
        if (prescale) {
            ChVectorDynamic<double> d = ChVectorDynamic<double>::Zero(n);
            for (int i = 0; i < n; i++) {
                const double a = std::abs(m_scaled.coeff(i, i));
                if (a > 0)
                    d(i) = 1.0 / std::sqrt(a);
            }
            for (int round = 0; round < 2; round++) {
                ChVectorDynamic<double> next = d;
                for (int i = 0; i < n; i++) {
                    if (d(i) > 0)
                        continue;
                    double m = 0;
                    for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                        if (d(it.col()) > 0)
                            m = std::max(m, std::abs(it.value()) * d(it.col()));
                    if (m > 0)
                        next(i) = 1.0 / m;
                }
                d = next;
            }
            for (int i = 0; i < n; i++)
                if (!(d(i) > 0))
                    d(i) = 1.0;
            for (int i = 0; i < n; i++)
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                    it.valueRef() *= d(i) * d(it.col());
            m_rscale = d;
            m_cscale = d;
        }
        ChVectorDynamic<double> fr(n), fc(n), cmax(n);
        for (int pass = 0; pass < 30; pass++) {
            double worst = 0;
            cmax.setZero();
            for (int i = 0; i < n; i++) {
                double r = 0;
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it) {
                    const double a = std::abs(it.value());
                    r = std::max(r, a);
                    cmax(it.col()) = std::max(cmax(it.col()), a);
                }
                fr(i) = r > 0 ? 1.0 / std::sqrt(r) : 1.0;
                if (r > 0)
                    worst = std::max(worst, std::abs(std::log(r)));
            }
            for (int j = 0; j < n; j++) {
                fc(j) = cmax(j) > 0 ? 1.0 / std::sqrt(cmax(j)) : 1.0;
                if (cmax(j) > 0)
                    worst = std::max(worst, std::abs(std::log(cmax(j))));
            }
            if (pass > 0 && worst < std::log(2.0))
                break;
            for (int i = 0; i < n; i++)
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                    it.valueRef() *= fr(i) * fc(it.col());
            m_rscale.array() *= fr.array();
            m_cscale.array() *= fc.array();
        }
        m_norm = Norm(m_scaled);
    }

    static double Norm(const ChSparseMatrix& M) {
        double nm = 0;
        for (int i = 0; i < M.outerSize(); i++) {
            double r = 0;
            for (ChSparseMatrix::InnerIterator it(M, i); it; ++it)
                r += std::abs(it.value());
            nm = std::max(nm, r);
        }
        return nm;
    }

    bool Symmetric() const {
        ChSparseMatrix d = m_scaled - ChSparseMatrix(m_scaled.transpose());
        double a = 0;
        for (int k = 0; k < d.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(d, k); it; ++it)
                a = std::max(a, std::abs(it.value()));
        return a <= 1e-10;
    }

    std::unique_ptr<OmpSparseFactor> NewEngine(bool symmetric, std::string& name) {
#if defined(OMP_HAVE_PARDISOMKL)
        (void)symmetric;
        name = "Intel oneMKL Pardiso LU";
        return std::unique_ptr<OmpSparseFactor>(new PardisoFactor());
#elif defined(__APPLE__)
        name = symmetric ? "Apple Accelerate LDLᵀ" : AccelerateHasLU() ? "Apple Accelerate LU" : "Apple Accelerate QR";
        return MakeAccelerateFactor(symmetric ? 1 : 2);
#else
        (void)symmetric;
        name = "Eigen SparseLU";
        return std::unique_ptr<OmpSparseFactor>(new EigenLUFactor());
#endif
    }

    // m_scaled without the rows and columns m_drop (identity there)
    void BuildReduced() {
        const int n = (int)m_scaled.rows();
        std::vector<char> drop(n, 0);
        for (int i : m_drop)
            drop[i] = 1;
        m_reduced.resize(n, n);
        Eigen::VectorXi cnt(n);
        for (int i = 0; i < n; i++) {
            if (drop[i]) {
                cnt(i) = 1;
                continue;
            }
            int c = 0;
            for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                c += !drop[it.col()];
            cnt(i) = c;
        }
        m_reduced.reserve(cnt);
        for (int i = 0; i < n; i++) {
            if (drop[i]) {
                m_reduced.insert(i, i) = 1.0;
                continue;
            }
            for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                if (!drop[it.col()])
                    m_reduced.insert(i, it.col()) = it.value();
        }
        m_reduced.makeCompressed();
    }

    bool FastSolve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) {
        return m_fast->Solve(b, x) && x.size() == b.size() && x.allFinite();
    }

    // lower bound of ‖M⁻¹‖∞ (inverse iteration from a fixed pseudo-random vector)
    double InverseNorm(double norm) {
        const int n = (int)m_scaled.rows();
        ChVectorDynamic<double> x(n), z;
        for (int i = 0; i < n; i++)
            x(i) = ((i * 7919) % 13 < 6 ? -1.0 : 1.0) * (1.0 + ((i * 104729) % 17) / 170.0);
        for (int i : m_drop)
            x(i) = 0;
        double g = 0;
        for (int k = 0; k < 2; k++) {
            x /= x.lpNorm<Eigen::Infinity>();
            if (!FastSolve(x, z))
                return std::numeric_limits<double>::infinity();
            g = std::max(g, z.lpNorm<Eigen::Infinity>());
            if (!(g * norm < kSingular)) {
                m_null = z / z.lpNorm<Eigen::Infinity>();  // ≈ a motion the matrix does not resist
                break;
            }
            x = z;
        }
        return g;
    }

    // fast factorization of m_scaled, or (reduced) of m_scaled without the rows m_drop
    bool TryFast(bool reduced) {
        if (reduced)
            BuildReduced();
        const ChSparseMatrix& M = reduced ? m_reduced : m_scaled;
        auto& e = m_engines[m_symmetric][reduced];
        if (!e)
            e = NewEngine(m_symmetric, m_engine_name[m_symmetric][reduced]);
        long& an = m_engine_n[m_symmetric][reduced];
        long& annz = m_engine_nnz[m_symmetric][reduced];
        bool analyze = m_changed || an != (long)M.rows() || annz != (long)M.nonZeros();
        if (reduced && m_engine_drop != m_drop) {
            analyze = true;
            m_engine_drop = m_drop;
        }
        m_fast_name = m_engine_name[m_symmetric][reduced];
        m_fast = e.get();
        m_fast_failed = false;
        if (!e->Factor(M, analyze)) {
            an = -1;
            m_fast_failed = true;
            return false;
        }
        an = (long)M.rows();
        annz = (long)M.nonZeros();
        const double norm = reduced ? Norm(M) : m_norm;
        m_cond = norm * InverseNorm(norm);
        if (!(m_cond < kSingular))
            return false;
        m_path = Path::Fast;
        m_max_cond = std::max(m_max_cond, m_cond);
        // the other factorizations are not needed now: free their memory
        for (int sy = 0; sy < 2; sy++)
            for (int rd = 0; rd < 2; rd++)
                if (sy != (int)m_symmetric || rd != (int)reduced) {
                    m_engines[sy][rd].reset();
                    m_engine_n[sy][rd] = -1;
                }
        if (reduced) {
            m_n_reduced++;
            m_max_drop = std::max(m_max_drop, (long)m_drop.size());
        } else
            m_n_fast++;
        Report();
        return true;
    }

    // Redundant constraint rows: the dependent columns of Cqᵀ (rank-revealing sparse QR of the
    // constraint block only, small next to the whole matrix). False when there are none.
    bool FindRedundant(int nvar) {
        m_drop.clear();
        m_redundant = false;
        const int n = (int)m_scaled.rows();
        if (nvar < 0) {
            nvar = 0;
            for (int i = 0; i < n; i++)
                if (m_scaled.coeff(i, i) != 0)
                    nvar = i + 1;
        }
        std::vector<int> rows;
        for (int i = nvar; i < n; i++)
            if (m_scaled.coeff(i, i) == 0)
                rows.push_back(i);  // rigid constraints (soft ones have a compliance on the diagonal)
        m_n_constraints = (long)rows.size();
        if (rows.empty())
            return false;
        // Cqᵀ: one column per constraint row
        std::vector<Eigen::Triplet<double>> t;
        for (int k = 0; k < (int)rows.size(); k++)
            for (ChSparseMatrix::InnerIterator it(m_scaled, rows[k]); it; ++it)
                if (it.col() < nvar)
                    t.emplace_back((int)it.col(), k, it.value());
        Eigen::SparseMatrix<double, Eigen::ColMajor, int> Ct(nvar, (int)rows.size());
        Ct.setFromTriplets(t.begin(), t.end());
        Ct.makeCompressed();
        std::vector<int> dep;
        if (!DependentColumns(Ct, dep))
            return false;
        for (int k : dep)
            m_drop.push_back(rows[k]);
        std::sort(m_drop.begin(), m_drop.end());
        m_redundant = true;
        return true;
    }

    void Report() {
        if (!m_note)
            return;
        char buf[300];
        std::string s;
        if (m_n_fast + m_n_reduced > 0) {
            std::snprintf(buf, sizeof buf, "%s of the equilibrated system (%ld factorization%s, condition estimate up to %.1e)",
                          m_fast_name.c_str(), m_n_fast + m_n_reduced, m_n_fast + m_n_reduced == 1 ? "" : "s", m_max_cond);
            s = buf;
            if (m_n_reduced > 0) {
                std::snprintf(buf, sizeof buf,
                              "; redundant constraints: up to %ld of %ld constraint rows left out in %ld factorization%s "
                              "(their reactions are carried by the equivalent constraints)",
                              m_max_drop, m_n_constraints, m_n_reduced, m_n_reduced == 1 ? "" : "s");
                s += buf;
            }
        }
        if (m_refused) {
            s += (s.empty() ? "" : "; ") + m_reason;
        } else if (m_n_qr > 0) {
            std::snprintf(buf, sizeof buf, "%ssparse QR for %ld factorization%s, because ", s.empty() ? "" : "; ", m_n_qr,
                          m_n_qr == 1 ? "" : "s");
            s += buf + m_reason;
        }
        // lines starting with "warning" are shown as warnings in the results
        *m_note = (m_warn ? "warning: direct solver: " : "direct solver: ") + s;
    }

    void UseQR(const std::string& reason) {
        m_reason = reason;
        m_qr_only = true;
        for (auto& row : m_engines)
            for (auto& e : row)
                e.reset();  // not used until the sparsity pattern changes
        for (auto& row : m_engine_n)
            for (auto& v : row)
                v = -1;
    }

    bool FactorizeQR() {
        if (!m_qr_analyzed || m_qr.rows() != m_scaled.rows())
            m_qr.analyzePattern(m_scaled);
        m_qr_analyzed = true;
        m_qr.factorize(m_scaled);
        m_path = Path::QR;
        m_n_qr++;
        Report();
        return m_qr.info() == Eigen::Success;
    }
};

// Chrono direct solver on OmpDirectCore (the SparseQR choice)
class OmpSolverSparseQR : public ChDirectSolverLS {
  public:
    explicit OmpSolverSparseQR(std::string* note = nullptr) : m_core(note) {}
    virtual Type GetType() const override { return Type::SPARSE_QR; }
    const OmpDirectCore* Core() const { return &m_core; }
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        m_nvar = (int)sysd.CountActiveVariables();
        return ChDirectSolverLS::Setup(sysd, analyze);
    }

  private:
    OmpDirectCore m_core;
    int m_nvar = -1;  // unknown when the matrix is set directly (SetupCurrent)

    virtual bool FactorizeMatrix(bool analyze) override { return m_core.Factorize(m_mat, m_nvar, analyze); }
    virtual bool SolveSystem() override { return m_core.Solve(m_rhs, m_sol); }
    virtual void PrintErrorMessage() override {
        std::cerr << "SparseQR (equilibrated) failed: " << m_core.QRError() << std::endl;
    }
};

// The SparseLU choice: Eigen's sparse LU of the unscaled matrix, as Chrono's ChSolverSparseLU. A matrix it
// cannot factorize (singular: redundant constraints, or a body, shaft or node that nothing holds or gives
// inertia) is solved by OmpDirectCore instead of failing at every step, and the run log says how often.
class OmpSolverSparseLU : public ChDirectSolverLS {
  public:
    explicit OmpSolverSparseLU(std::string* note = nullptr) : m_note(note) {}
    virtual Type GetType() const override { return Type::SPARSE_LU; }
    // the robust solver used for the systems SparseLU could not factorize (null before the first)
    const OmpDirectCore* Core() const { return m_use_core ? m_core.get() : nullptr; }
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        m_nvar = (int)sysd.CountActiveVariables();
        return ChDirectSolverLS::Setup(sysd, analyze);
    }

  private:
    Eigen::SparseLU<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_lu;
    std::unique_ptr<OmpDirectCore> m_core;
    std::string m_core_note;
    std::string* m_note;
    int m_nvar = -1;
    bool m_analyzed = false, m_use_core = false, m_empty = false;
    long m_n = 0, m_failed = 0;

    virtual bool FactorizeMatrix(bool analyze) override {
        if (m_mat.rows() == 0) {
            m_use_core = false;
            m_empty = true;
            return true;
        }
        m_empty = false;
        m_n++;
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(m_mat);
            m_analyzed = true;
        }
        m_lu.factorize(m_mat);
        m_use_core = m_lu.info() != Eigen::Success;
        bool ok = true;
        if (m_use_core) {
            m_failed++;
            if (!m_core)
                m_core.reset(new OmpDirectCore(&m_core_note));
            ok = m_core->Factorize(m_mat, m_nvar, true);
        }
        if (m_note && m_failed > 0) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "direct solver: SparseLU could not factorize %ld of %ld system matrices (singular: redundant "
                          "constraints, or a body, shaft or node that nothing holds or gives inertia); those were solved "
                          "by the SparseQR choice (",
                          m_failed, m_n);
            std::string d = m_core_note.rfind("direct solver: ", 0) == 0 ? m_core_note.substr(15) : m_core_note;
            *m_note = buf + d + ")";
        }
        return ok;
    }
    virtual bool SolveSystem() override {
        if (m_empty || m_rhs.size() == 0) {
            m_sol.resize(0);
            return true;
        }
        if (m_use_core)
            return m_core->Solve(m_rhs, m_sol);
        m_sol = m_lu.solve(m_rhs);
        return m_lu.info() == Eigen::Success;
    }
    virtual void PrintErrorMessage() override {
        std::cerr << "SparseLU failed: " << (m_core ? m_core->QRError() : m_lu.lastErrorMessage()) << std::endl;
    }
};

// The VI solvers start every step from zero multipliers (Chrono's default). In velocity-level time
// stepping a warm start carries the error left by the previous step into the next one amplified, so
// that joint chains diverge as soon as the iteration stops short of the tolerance (and ADMM settles
// on wrong reactions).
const char* omp_solver_note(const OmpSys* s) {
    return s->solver_note.c_str();
}

void omp_set_solver(OmpSys* s, int kind) {
    s->solver_kind = kind;
    s->vi_iterations = 0;
    s->solver_note.clear();
    if (s->multicore)
        return;  // ChSystemMulticore: its own iterative solver (APGD for NSC)
#ifdef OMP_HAVE_PARDISOMKL
    if (kind == 6) {
        // Intel oneMKL Pardiso (Chrono::PardisoMKL): fast multithreaded sparse direct solver (Chrono's
        // default of one MKL thread would make it single-threaded)
        auto solver = chrono_types::make_shared<ChSolverPardisoMKL>(std::max(1u, std::thread::hardware_concurrency()));
        solver->UseSparsityPatternLearner(true);
        solver->LockSparsityPattern(false);
        s->sys.SetSolver(solver);
        return;
    }
#endif
#if !defined(OMP_HAVE_PARDISOMKL) && defined(__APPLE__)
    if (kind == 6) {
        // Apple Silicon: OmpSolverSparseQR runs OmpDirectCore backed by Apple Accelerate
        // (Ruiz-equilibrated LDL^T for symmetric matrices, LU on macOS 15.5+ or QR otherwise)
        // with empty-matrix guards, redundant-constraint elimination, iterative refinement,
        // and Eigen SparseQR fallback on rank-deficient systems (e.g. step-0 zero-stiffness DOFs).
        auto solver = chrono_types::make_shared<OmpSolverSparseQR>(&s->solver_note);
        solver->UseSparsityPatternLearner(true);
        solver->LockSparsityPattern(false);
        s->sys.SetSolver(solver);
        return;
    }
#endif
#ifdef OMP_HAVE_MUMPS
    if (kind == 7) {
        auto solver = chrono_types::make_shared<ChSolverMumps>();
        solver->UseSparsityPatternLearner(true);
        solver->LockSparsityPattern(false);
        s->sys.SetSolver(solver);
        return;
    }
#endif
    if (kind == 6 || kind == 7)
        kind = 0;  // not built: sparse LU (reported by the model check)
    if (kind == 5) {
        // ADMM: variational inequalities with stiffness / damping blocks (springs, FEA),
        // inner linear systems solved by sparse QR
        // inner linear systems: sparse LU. (Sparse QR made each ADMM step ~18x slower on FEA
        // contact models: its factorization has far more fill-in.)
        auto inner = chrono_types::make_shared<ChSolverSparseLU>();
        inner->UseSparsityPatternLearner(true);
        inner->LockSparsityPattern(false);
        auto solver = chrono_types::make_shared<ChSolverADMM>(inner);
        solver->SetMaxIterations(200);
        solver->SetToleranceDual(1e-8);
        solver->SetTolerancePrimal(1e-8);
        s->vi_iterations = 200;
        s->sys.SetSolver(solver);
        return;
    }
    if (kind >= 2) {
        // iterative variational-inequality solvers: handle box constraints (clutch slip,
        // brakes, freewheels) that direct solvers treat as rigid
        std::shared_ptr<ChIterativeSolverVI> solver;
        switch (kind) {
            case 3: solver = chrono_types::make_shared<ChSolverAPGD>(); break;
            case 4: solver = chrono_types::make_shared<ChSolverPSOR>(); break;
            default: solver = chrono_types::make_shared<ChSolverBB>(); break;
        }
        solver->SetMaxIterations(600);
        solver->SetTolerance(1e-10);
        s->vi_iterations = 600;
        s->sys.SetSolver(solver);
        return;
    }
    std::shared_ptr<ChDirectSolverLS> solver;
    if (kind == 1)
        solver = chrono_types::make_shared<OmpSolverSparseQR>(&s->solver_note);
    else
        solver = chrono_types::make_shared<OmpSolverSparseLU>(&s->solver_note);
    solver->UseSparsityPatternLearner(true);
    solver->LockSparsityPattern(false);
    s->sys.SetSolver(solver);
}

// Joint end stops are one-sided constraints (c >= 0, reaction >= 0, one of them zero). The direct
// solvers treat every constraint as an equality, which pins a limited joint halfway between its two
// stops. This wrapper solves the complementarity problem around a direct solver by an active-set
// iteration: only the stops in contact are put in the matrix; a stop is added when the solution
// would pass it and released when its reaction would pull. A step needs one factorization, plus one
// for each change of the set of stops in contact.
class LimitDirectSolver : public ChSolver {
  public:
    LimitDirectSolver(std::shared_ptr<ChDirectSolverLS> inner, const std::vector<ChConstraint*>* limits)
        : m_inner(inner), m_limits(limits) {}
    ChDirectSolverLS* Inner() const { return m_inner.get(); }

    virtual bool IsIterative() const override { return false; }
    virtual bool IsDirect() const override { return true; }
    // the matrix is assembled again whenever the set of stops in contact changes
    virtual bool SolveRequiresMatrix() const override { return true; }

    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        if (Stops(sysd).empty())
            return m_inner->Setup(sysd, analyze);
        m_analyze |= analyze;
        return true;  // factorized in Solve, once the set of stops in contact is chosen
    }

    virtual double Solve(ChSystemDescriptor& sysd) override {
        auto stops = Stops(sysd);
        if (stops.empty())
            return m_inner->Solve(sysd);
        const int n = (int)stops.size();
        const double tol = 1e-12;
        std::vector<char> on(n);
        for (int i = 0; i < n; i++)
            on[i] = m_engaged.count(stops[i]) ? 1 : 0;  // start from the previous set
        double result = 0;
        bool solved = false;
        for (int it = 0; it < 10 * n + 20; it++) {
            for (int i = 0; i < n; i++)
                stops[i]->SetActive(on[i] != 0);
            sysd.UpdateCountsAndOffsets();
            if (!m_inner->Setup(sysd, m_analyze || on != m_factorized))
                break;
            m_analyze = false;
            m_factorized = on;
            result = m_inner->Solve(sysd);
            std::vector<int> wrong;
            for (int i = 0; i < n; i++) {
                if (on[i]) {
                    if (stops[i]->GetLagrangeMultiplier() < -tol)
                        wrong.push_back(i);  // pulling: release
                } else {
                    stops[i]->SetLagrangeMultiplier(0);
                    if (stops[i]->ComputeResidual() < -tol)
                        wrong.push_back(i);  // passing the stop: engage
                }
            }
            solved = wrong.empty();
            if (solved)
                break;
            // change all wrong stops at once; if that keeps cycling, one at a time (Murty's rule)
            if (it > n + 5)
                wrong.resize(1);
            for (int i : wrong)
                on[i] = !on[i];
        }
        m_engaged.clear();
        for (int i = 0; i < n; i++) {
            stops[i]->SetActive(true);
            if (on[i])
                m_engaged.insert(stops[i]);
            else
                stops[i]->SetLagrangeMultiplier(0);
        }
        sysd.UpdateCountsAndOffsets();
        if (!solved)
            std::cerr << "joint limits: the active-set iteration did not converge" << std::endl;
        return result;
    }

  private:
    std::vector<ChConstraint*> Stops(ChSystemDescriptor& sysd) const {
        std::set<ChConstraint*> all(m_limits->begin(), m_limits->end());
        std::vector<ChConstraint*> found;
        for (auto c : sysd.GetConstraints())
            if (c->IsActive() && all.count(c))
                found.push_back(c);
        return found;
    }

    std::shared_ptr<ChDirectSolverLS> m_inner;
    const std::vector<ChConstraint*>* m_limits;
    std::set<ChConstraint*> m_engaged;
    std::vector<char> m_factorized;
    bool m_analyze = true;
};

// Called before a solve: joints with limits need the active-set wrapper around a direct solver
// (the iterative VI solvers handle the one-sided constraints themselves).
static void WrapLimitSolver(OmpSys* s) {
    if (s->limits.empty() || s->multicore)
        return;
    if (auto direct = std::dynamic_pointer_cast<ChDirectSolverLS>(s->sys.GetSolver()))
        s->sys.SetSolver(chrono_types::make_shared<LimitDirectSolver>(direct, &s->limits));
}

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

// Without contacts, a VI solve is given many more iterations: joints and joint chains need them,
// and the solver stops as soon as it reaches its tolerance. Contact problems rarely reach it, so
// they keep the base count (600 for BB / APGD / PSOR: with 300 cold-started iterations the joints and
// motors of a contact-loaded mechanism, e.g. a speed motor stirring bodies, stay ~1e-3 off; 600
// bring that to ~1e-4 at 1.65× the cost; warm starting did not help).
static void SetViIterations(OmpSys* s) {
    if (s->vi_iterations <= 0)
        return;
    if (auto it = std::dynamic_pointer_cast<ChIterativeSolverVI>(s->sys.GetSolver())) {
        int n = s->sys.GetContactContainer()->GetNumContacts() > 0 ? s->vi_iterations : 2000;
        if (s->vi_iteration_cap > 0)
            n = std::min(n, s->vi_iteration_cap);
        it->SetMaxIterations(n);
    }
}

// Springs and dampers supply their stiffness / damping Jacobians only when flagged stiff. Without
// them the static, modal and frequency analyses see no stiffness at all.
static void StiffenSprings(OmpSys* s) {
    for (auto& l : s->sys.GetLinks()) {
        if (auto t = std::dynamic_pointer_cast<ChLinkTSDA>(l))
            t->IsStiff(true);
        else if (auto r = std::dynamic_pointer_cast<ChLinkRSDA>(l))
            r->IsStiff(true);
    }
}

// Under first-order EulerImplicitLinearized on pure rigid-body systems, non-stiff explicit TSDA/RSDA
// springs form Symplectic Euler (zero artificial damping, O(h^2) phase), whereas stiff springs/dampers
// (omega*h > 0.25 or c*h/m > 0.25) exceed explicit stability and require exact implicit Jacobians.
static void StiffenStiffSpringsForStep(OmpSys* s, double h) {
    if (h <= 0.0 || (s->solver_kind >= 2 && s->solver_kind <= 4))
        return;
    bool changed = false;
    auto body_inv_mass = [](ChBodyFrame* bf) -> double {
        auto* b = dynamic_cast<ChBody*>(bf);
        if (!b || b->IsFixed())
            return 0.0;
        double m = b->GetMass();
        return (m > 0.0 && std::isfinite(m)) ? 1.0 / m : 0.0;
    };
    auto body_inv_inertia = [](ChBodyFrame* bf) -> double {
        auto* b = dynamic_cast<ChBody*>(bf);
        if (!b || b->IsFixed())
            return 0.0;
        auto I = b->GetInertiaXX();
        double imin = std::min({I.x(), I.y(), I.z()});
        return (imin > 0.0 && std::isfinite(imin)) ? 1.0 / imin : 0.0;
    };
    for (auto& l : s->sys.GetLinks()) {
        if (auto t = std::dynamic_pointer_cast<ChLinkTSDA>(l)) {
            double inv_m = body_inv_mass(t->GetBody1()) + body_inv_mass(t->GetBody2());
            if (inv_m > 0.0) {
                double k = std::abs(t->GetSpringCoefficient());
                double c = std::abs(t->GetDampingCoefficient());
                if (k * h * h * inv_m > 0.0625 || c * h * inv_m > 0.25) {
                    t->IsStiff(true);
                    changed = true;
                }
            }
        } else if (auto r = std::dynamic_pointer_cast<ChLinkRSDA>(l)) {
            double inv_I = body_inv_inertia(r->GetBody1()) + body_inv_inertia(r->GetBody2());
            if (inv_I > 0.0) {
                double k = std::abs(r->GetSpringCoefficient());
                double c = std::abs(r->GetDampingCoefficient());
                if (k * h * h * inv_I > 0.0625 || c * h * inv_I > 0.25) {
                    r->IsStiff(true);
                    changed = true;
                }
            }
        }
    }
    if (changed)
        s->sys.Setup();
}

static void ReduceModal(OmpSys* s) {
    bool any = false;
    for (auto& mm : s->modal)
        any |= !mm.reduced;
    if (!any)
        return;
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    // Some elements (e.g. ChElementShellReissner4) cache the strain measures of their last internal-force evaluation and
    // build the tangent stiffness from them: evaluate the force residual once, so that the stiffness matrix that goes into
    // the reduction is the real one (before this, K of a reduced Reissner shell was empty and the eigensolver failed
    // with "SymShiftInvert: factorization failed with the given shift").
    {
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        ChVectorDynamic<> R(assembly.GetNumCoordsVelLevel());
        R.setZero();
        assembly.IntLoadResidual_F(0, R, 1.0);
    }
    for (auto& mm : s->modal) {
        if (mm.reduced)
            continue;
        const bool herting = mm.method == 1;
        const int n_int = (int)mm.assembly->GetNumCoordinatesVelInternal();
        const int n_bou = (int)mm.assembly->GetNumCoordinatesVelBoundary();
        // Craig-Bampton solves on internal DOFs (M_II, K_II); Herting solves on full DOFs (boundary + internal).
        // Krylov-Schur requires 2 * nmodes < n_eig - 1.
        const int n_eig = herting ? (n_bou + n_int) : n_int;
        const int max_modes = (n_eig - 2) / 2;
        if (n_int <= 0 || max_modes < (herting ? 6 : 1)) {
            throw std::runtime_error(
                herting ? "Herting modal reduction needs at least 14 active DOFs (6 rigid-body modes) and internal nodes"
                        : "modal reduction needs at least 4 internal DOFs (refine the mesh or reduce boundary nodes)");
        }
        int nmodes = std::min(mm.nmodes, max_modes);
        nmodes = std::max(herting ? 6 : 1, nmodes);

        double base_freq = 1e-5;
        ChSparseMatrix full_K, full_M, full_Cq;
        mm.assembly->GetSubassemblyMatrices(&full_K, nullptr, &full_M, &full_Cq);
        if (herting) {
            // Free-free Herting has 6 zero-frequency rigid-body modes: a hardcoded 1e-5 Hz shift
            // is lost in roundoff against stiff K and makes ShiftInvertOperator factorization singular.
            // Scale the shift from the stiffness and mass diagonals (as in UndampedSolve).
            double k_diag = 0.0, m_diag = 0.0;
            for (int k = 0; k < full_K.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(full_K, k); it; ++it)
                    if (it.row() == it.col())
                        k_diag += it.value();
            for (int k = 0; k < full_M.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(full_M, k); it; ++it)
                    if (it.row() == it.col())
                        m_diag += it.value();
            const double scale = m_diag > 0.0 ? std::sqrt(std::abs(k_diag) / m_diag) : 0.0;
            base_freq = std::max(1e-5, 1e-5 * scale / CH_2PI);
        }

        auto eig = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
        ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> solver(nmodes, base_freq, true, false, eig);
        ChCmsDampingRayleigh damping(mm.alpha, mm.beta);
        // the static modes solve [K_II Cq_IIᵀ; Cq_II 0]: Chrono's default, an unscaled ChSolverSparseQR, drops
        // the constraint columns of stiff parts and is slow on large ones
        mm.assembly->SetModalSolver(chrono_types::make_shared<OmpSolverSparseQR>());
        mm.assembly->DoModalReduction(full_M, full_K, full_Cq, solver, damping);
        mm.reduced = true;
    }
}

// The default direct solver of the system (also inside the joint-limit wrapper), or null
static const OmpDirectCore* DirectCore(OmpSys* s) {
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver))
        return qr->Core();
    if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver))
        return lu->Core();
    return nullptr;
}

// Where a free motion (unknowns of the system) moves the model: the FE nodes and bodies that move most,
// their centre and main directions, e.g. "free motion: 120 FE nodes around (0.5, 0.1, 0.1), mostly
// along y and z" (positions in m).
static std::string DescribeMotion(OmpSys* s, const ChVectorDynamic<double>& x) {
    struct Item {
        ChVector3d pos, u;
        std::string body;
    };
    std::vector<Item> items;
    auto take = [&](ChVariables& v, const ChVector3d& pos, const std::string& body) {
        const int o = (int)v.GetOffset();
        if (v.IsActive() && o >= 0 && o + 3 <= x.size())
            items.push_back({pos, ChVector3d(x(o), x(o + 1), x(o + 2)), body});
    };
    for (auto& nd : s->nodes) {
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nd))
            take(nr->Variables(), nr->GetPos(), "");
        else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nd))
            take(nx->Variables(), nx->GetPos(), "");
    }
    for (auto& b : s->bodies)
        if (b && !b->IsFixed())
            take(b->Variables(), b->GetPos(), b->GetName().empty() ? std::string("a body") : "body '" + b->GetName() + "'");
    double umax = 0;
    for (auto& it : items)
        umax = std::max(umax, it.u.Length());
    if (!(umax > 0))
        return "";
    ChVector3d c(0, 0, 0), dir(0, 0, 0);
    int nodes = 0, selected = 0;
    std::string bodies;
    for (auto& it : items) {
        if (it.u.Length() < 0.3 * umax)
            continue;
        selected++;
        c += it.pos;
        dir += ChVector3d(std::abs(it.u.x()), std::abs(it.u.y()), std::abs(it.u.z()));
        if (it.body.empty())
            nodes++;
        else if (bodies.size() < 200)
            bodies += (bodies.empty() ? "" : ", ") + it.body;
    }
    if (selected == 0)
        return "";
    c /= (double)selected;
    // the directions with at least half of the largest motion, e.g. "y and z"
    const double big = std::max(dir.x(), std::max(dir.y(), dir.z()));
    std::vector<std::string> axes;
    for (int k = 0; k < 3; k++)
        if (dir[k] >= 0.5 * big)
            axes.push_back(std::string(1, "xyz"[k]));
    std::string axis = axes[0];
    for (size_t k = 1; k < axes.size(); k++)
        axis += (k + 1 == axes.size() ? " and " : ", ") + axes[k];
    char buf[200];
    std::string who = nodes > 0 ? std::to_string(nodes) + " FE node" + (nodes == 1 ? "" : "s") : "";
    if (!bodies.empty())
        who += (who.empty() ? "" : " and ") + bodies;
    std::snprintf(buf, sizeof buf, " around (%.4g, %.4g, %.4g), mostly along %s", c.x(), c.y(), c.z(), axis.c_str());
    return "free motion: " + who + buf;
}

// After a solve: the free motion found by the default direct solver is named in the run log, and a
// system too large for sparse QR is an error (instead of results from an unsolved system).
static void CheckFreeMotion(OmpSys* s) {
    const OmpDirectCore* core = DirectCore(s);
    if (!core || !core->FreeMotion())
        return;
    const std::string where = DescribeMotion(s, core->FreeMotionVector());
    if (!where.empty() && s->solver_note.find("free motion:") == std::string::npos)
        s->solver_note += "; " + where + " (add a support, joint or spring that holds it)";
    if (core->Refused())
        throw std::runtime_error(s->solver_note);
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
    if (s->solver_kind < 2 || s->solver_kind > 4) {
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
    fs.valid = true;
    s->state_saved = true;
    return 0;
    OMP_CATCH(-1)
}

int omp_state_restore(OmpSys* s) {
    OMP_TRY
    if (!s->state_saved)
        throw std::runtime_error("no saved state");
    auto ast = AdaptState(s);
    if (ast && ast->fast_state.valid) {
        auto& fs = ast->fast_state;
        s->sys.Setup();
        if (s->sys.GetNumCoordsPosLevel() != fs.np || s->sys.GetNumCoordsVelLevel() != fs.nv)
            throw std::runtime_error("inconsistent number of states in binary checkpoint");
        unsigned int cc_nc = s->sys.GetContactContainer() ? s->sys.GetContactContainer()->GetNumConstraints() : 0;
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
        ast->last_jac_h = 0.0;
        ast->curr_max_peeq = ComputeMaxPlasticStrain(s);
        ast->last_plastic_inc = 0.0;
        s->lin.on = false;
        return 0;
    }
    // Fallback to ASCII checkpoint if present
    ChCheckpointASCII cp(ChCheckpoint::Type::SYSTEM);
    std::istringstream is(s->state);
    cp.ReadStream(is);
    cp.Load(&s->sys);
    if (ast) {
        ast->last_jac_h = 0.0;
        ast->curr_max_peeq = ComputeMaxPlasticStrain(s);
        ast->last_plastic_inc = 0.0;
    }
    s->lin.on = false;
    return 0;
    OMP_CATCH(-1)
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

void omp_lu_stats(OmpSys* s, uint64_t* total_steps, uint64_t* factorizations) {
    if (total_steps)
        *total_steps = 0;
    if (factorizations)
        *factorizations = 0;
    if (!s)
        return;
    auto ast = AdaptState(s);
    if (total_steps)
        *total_steps = ast->total_steps;
    if (factorizations)
        *factorizations = ast->total_factorizations;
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
        for (auto& nd : s->nodes) {
            if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nd)) {
                if (nr->IsFixed())
                    continue;
                double m = nr->GetMass();
                if (m <= 0.0)
                    m = 1e-3;
                ChVector3d v = nr->GetPosDt();
                ChVector3d wl = nr->GetAngVelLocal();
                ke_fe += 0.5 * m * v.Length2() + 0.5 * wl.eigen().dot((nr->GetInertia() * wl).eigen());
                if (nr->GetInertia().norm() <= 0.0)
                    ke_fe += 0.5 * 1e-6 * wl.Length2();
            } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nd)) {
                if (nx->IsFixed())
                    continue;
                double m = nx->GetMass();
                if (m <= 0.0)
                    m = 1e-3;
                ke_fe += 0.5 * m * nx->GetPosDt().Length2();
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

}  // extern "C"

void PrepareStepSolver(OmpSys* s) {
    WrapLimitSolver(s);
    SetViIterations(s);
}

namespace {
// Load scaling callback for ChStaticNonLinearAnalysisIncremental fallback in omp_static:
// scales all time-dependent nodal/body loads, system gravity, and multiphysics automatic gravity.
class OmpIncrementalLoads : public ChStaticNonLinearAnalysisIncremental::LoadIncrementCallback {
  public:
    OmpIncrementalLoads(OmpSys* sys, const ChVector3d& g0, const std::vector<bool>& mp_grav)
        : s(sys), g0(g0), mp_grav(mp_grav) {}
    void OnLoadScaling(const double load_scaling, const int, ChStaticNonLinearAnalysisIncremental*) override {
        if (s->Cancelled())
            throw std::runtime_error("stopped");
        s->load_scale = load_scaling;
        s->ApplyTimeLoads(s->sys.GetChTime());
        ChVector3d g = g0 * load_scaling;
        s->sys.SetGravitationalAcceleration(g);
        for (size_t i = 0; i < s->mp.size() && i < mp_grav.size(); ++i) {
            if (!mp_grav[i])
                continue;
            if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                md->SetAutomaticGravity(true, g);
            else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                mt->SetAutomaticGravity(true, g);
        }
    }

  private:
    OmpSys* s;
    ChVector3d g0;
    std::vector<bool> mp_grav;
};
}  // namespace

extern "C" {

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
    s->ApplyTimeLoads(s->sys.GetChTime() + h);
    s->VehicleAdvance(h);
    WrapLimitSolver(s);
    SetViIterations(s);
    // (the return value of DoStepDynamics is always true: Newton solves that hit the iteration limit
    // are counted by the implicit timestepper instead)
    auto ast = AdaptState(s);
    auto ts = s->sys.GetTimestepper();
    auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(ts);
    if (ti && s->meshes.empty() && ast && ast->total_steps == 0)
        StiffenStiffSpringsForStep(s, h);
    const bool multi_iter = ti && IsMultiIterImplicit(ts);
    bool forced_jac_refresh = false;
    if (ast && ast->auto_jacobian && multi_iter && ast->last_jac_h > 0.0 &&
        std::abs(h - ast->last_jac_h) > 0.02 * ast->last_jac_h) {
        // ChTimestepperImplicit::OnAdvance does not auto-invalidate the factored tangent matrix
        // when the caller changes dt; temporarily switch to EVERY_STEP for this step only.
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
        double peeq_after = ComputeMaxPlasticStrain(s);
        ast->last_plastic_inc = std::abs(peeq_after - peeq_before);
        ast->curr_max_peeq = peeq_after;
    }
    if (const OmpDirectCore* core = DirectCore(s))
        if (core->Refused())
            CheckFreeMotion(s);  // throws: the step was not solved
    // cumulative number of Newton solves accepted without convergence (0 for the other integrators)
    unsigned int terminated = 0;
    if (ti)
        terminated = ti->GetNumTerminated();
    return (int)std::min<unsigned int>(terminated, 1000000000u);
    OMP_CATCH(-1)
}

int omp_static(OmpSys* s, int nonlinear) {
    OMP_TRY
    s->lin.on = false;
    // Chrono's multiphysics temperature field keeps T at the velocity level, which a static
    // analysis sets to zero: only parts whose temperatures are all imposed can be solved statically
    for (auto& m : s->mp)
        if (m.tf)
            for (auto& nd : m.nodes)
                if (!m.tf->NodeData(nd).IsFixed())
                    throw std::runtime_error(
                        "a static analysis cannot solve the temperatures of multiphysics thermal / thermo-elastic parts "
                        "(free temperatures would become 0 K): use a Transient study until steady state, a scalar-field "
                        "heat conduction part (Tetra 4_P), or impose the temperature on every node");
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    // the rigid-system VI solvers cannot take stiffness matrices
    if (s->solver_kind < 2 || s->solver_kind > 4)
        StiffenSprings(s);
    WrapLimitSolver(s);
    SetViIterations(s);
    bool ok;
    if (nonlinear && !s->limits.empty()) {
        // Chrono's nonlinear statics solves for multiplier increments, whose sign says nothing about
        // a one-sided stop. Repeating the linear analysis is the same Newton iteration written in the
        // total multipliers.
        ok = false;
        ChState x, x_prev;
        ChStateDelta v;
        double t;
        for (int it = 0; it < 50 && !ok; it++) {
            if (!s->sys.DoStaticLinear())
                break;
            x.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
            v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
            s->sys.StateGather(x, v, t);
            ok = it > 0 && (x - x_prev).lpNorm<Eigen::Infinity>() < 1e-9;
            x_prev = x;
        }
    } else if (nonlinear) {
        s->sys.Setup();
        ChState x0, x;
        ChStateDelta v0, v;
        double t0 = s->sys.GetChTime(), t_after = t0;
        x0.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        v0.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(x0, v0, t0);
        // Reference applied-force scale at initial state x0 for convergence check
        // (ChSystem::DoStaticNonlinear returns true even when Newton fails to converge).
        ChVectorDynamic<> R0(s->sys.GetNumCoordsVelLevel());
        R0.setZero();
        s->sys.LoadResidual_F(R0, 1.0);
        const double f0_inf = R0.size() > 0 ? R0.lpNorm<Eigen::Infinity>() : 0.0;
        auto static_converged = [&](const ChState& xs) -> bool {
            if (!xs.allFinite())
                return false;
            ChVectorDynamic<> R(s->sys.GetNumCoordsVelLevel());
            ChVectorDynamic<> Qc(s->sys.GetNumConstraints());
            ChVectorDynamic<> L(s->sys.GetNumConstraints());
            R.setZero();
            Qc.setZero();
            L.setZero();
            s->sys.StateGatherReactions(L);
            s->sys.LoadResidual_F(R, 1.0);
            s->sys.LoadResidual_CqL(R, L, 1.0);
            s->sys.LoadConstraint_C(Qc, 1.0, 0.0);
            const double r_inf = R.size() > 0 ? R.lpNorm<Eigen::Infinity>() : 0.0;
            const double c_inf = Qc.size() > 0 ? Qc.lpNorm<Eigen::Infinity>() : 0.0;
            const double l_inf = L.size() > 0 ? L.lpNorm<Eigen::Infinity>() : 0.0;
            const double f_scale = std::max({1.0, f0_inf, l_inf});
            return std::isfinite(r_inf) && std::isfinite(c_inf) && r_inf <= 1e-2 * f_scale && c_inf <= 1e-2;
        };
        ok = s->sys.DoStaticNonlinear(20);
        x.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(x, v, t_after);
        if (!ok || !static_converged(x)) {
            // Single-step undamped Newton can overshoot J <= 0 on large-strain near-incompressible solids
            // or diverge on highly flexible nonlinear beams; restore x0 and retry with incremental load
            // ramping and adaptive Newton step halving.
            s->sys.StateScatter(x0, v0, t0, UpdateFlags::UPDATE_ALL);
            s->solver_note.clear();
            const ChVector3d g0 = s->sys.GetGravitationalAcceleration();
            const double prev_scale = s->load_scale;
            std::vector<bool> mp_grav(s->mp.size(), false);
            for (size_t i = 0; i < s->mp.size(); ++i) {
                if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                    mp_grav[i] = md->GetAutomaticGravity();
                else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                    mp_grav[i] = mt->GetAutomaticGravity();
            }
            auto restore_loads = [&]() {
                s->load_scale = prev_scale;
                s->sys.SetGravitationalAcceleration(g0);
                for (size_t i = 0; i < s->mp.size(); ++i) {
                    if (!mp_grav[i])
                        continue;
                    if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                        md->SetAutomaticGravity(true, g0);
                    else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                        mt->SetAutomaticGravity(true, g0);
                }
                s->ApplyTimeLoads(s->sys.GetChTime());
            };
            try {
                ChStaticNonLinearAnalysisIncremental inc;
                inc.SetIncrementalSteps(8);
                inc.SetMaxIterationsNewton(15);
                inc.SetAdaptiveNewtonON(1, 1.5);
                inc.SetCorrectionTolerance(1e-5, 1e-9);
                inc.SetLoadIncrementCallback(chrono_types::make_shared<OmpIncrementalLoads>(s, g0, mp_grav));
                ok = s->sys.DoStaticAnalysis(inc);
            } catch (...) {
                restore_loads();
                throw;
            }
            restore_loads();
            s->sys.StateGather(x, v, t_after);
            ok = ok && static_converged(x);
        }
    } else {
        // the state before and after the linear solve: element forces are read as K(x0)·(x1 − x0) afterwards
        // (LinearEval); cleared by every step and state change
        s->sys.Setup();
        auto& L = s->lin;
        L.x0.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        L.v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(L.x0, L.v, L.t);
        ok = s->sys.DoStaticLinear();
        L.x1.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        s->sys.StateGather(L.x1, L.v, L.t);
        L.on = ok && L.x0.size() == L.x1.size();
    }
    CheckFreeMotion(s);
    s->engaged_limits.clear();
    for (auto c : s->limits)
        if (c->GetLagrangeMultiplier() > 1e-12)
            s->engaged_limits.insert(c);
    if (!ok) {
        s->err = "static analysis did not converge";
        return -1;
    }
    return 0;
    OMP_CATCH(-1)
}

double omp_time(OmpSys* s) {
    return s->sys.GetChTime();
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

// Matrices of a frequency response in progress: [K(1 + i·eta) + iωR − ω²M, Cqᵀ; Cq, 0] x = [F; 0]
struct OmpFreqJob {
    using C = std::complex<double>;
    using SpC = Eigen::SparseMatrix<C, Eigen::ColMajor>;
    int n = 0, m = 0;
    double eta = 0, kscale = 1;
    std::vector<Eigen::Triplet<double>> tK, tM, tR, tC;
    std::vector<double> freqs, omega;
    Eigen::VectorXcd rhs;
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
    // frequencies are independent: solve them in parallel, each thread reusing its symbolic
    // factorization (the sparsity pattern is the same at every frequency)
    int nthreads = std::max(1, std::min<int>(cnt, (int)std::thread::hardware_concurrency()));
    std::vector<std::string> errors(nthreads);
    std::vector<std::thread> pool;
    for (int th = 0; th < nthreads; th++) {
        pool.emplace_back([&, th]() {
            try {
                Eigen::SparseLU<SpC, Eigen::COLAMDOrdering<int>> lu;
                bool analyzed = false;
                for (int k = k0 + th; k < k1; k += nthreads) {
                    if (s->Cancelled())
                        return;
                    SpC A = job->kkt(job->omega[k]);
                    if (!analyzed) {
                        lu.analyzePattern(A);
                        analyzed = true;
                    }
                    lu.factorize(A);
                    if (lu.info() != Eigen::Success)
                        throw std::runtime_error("the linearized system is singular at " + std::to_string(job->freqs[k]) +
                                                 " Hz (a motion that no support, spring, mass or damping resists, e.g. a "
                                                 "free rigid-body motion at 0 Hz)");
                    Eigen::VectorXcd x = lu.solve(job->rhs);
                    for (int i = 0; i < n; i++)
                        s->eigvects(i, k) = x(i);
                }
            } catch (std::exception& e) {
                errors[th] = e.what();
            }
        });
    }
    for (auto& t : pool)
        t.join();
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
    if (k < 0 || k >= s->eigvects.cols())
        return 0;
    double m = 0;
    for (int i = 0; i < s->eigvects.rows(); i++)
        m = std::max(m, std::abs(s->eigvects(i, k)));
    return m;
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


// ----------------------------------------------------------------- more Chrono classes

int omp_lock_link_add(OmpSys* s, int type, int ia, int ib, const double pa[3], const double pb[3], const double axis[3],
                      const double* p, int np, int fn, const double* pts, int npts) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto b1 = s->Body(ia);
    auto b2 = s->Body(ib);
    ChFrame<> fr(V(pa), QuatZ(V(axis)));
    std::shared_ptr<ChLinkLock> l;
    switch (type) {
        case 0: {
            // revolute brake: braking torque = Tmax · command(t)
            auto k = chrono_types::make_shared<ChLinkLockBrake>();
            k->Initialize(b1, b2, fr);
            k->SetStickingCoeff(P(1, 1.0));
            auto f = s->Fn(fn, 1.0);
            double tmax = P(0);
            k->SetBrakeTorque(tmax * f->GetVal(0));
            s->prestep.push_back([k, f, tmax](double t) { k->SetBrakeTorque(tmax * f->GetVal(t)); });
            l = k;
            break;
        }
        case 1: {
            auto k = chrono_types::make_shared<ChLinkLockClearance>();
            k->Initialize(b1, b2, fr);
            k->SetClearance(P(0, 0.001));
            k->SetDiameter(P(1, 0.02));
            k->SetFriction(P(2, 0.1));
            k->SetRestitution(P(3, 0.5));
            l = k;
            break;
        }
        case 2: {
            // distance between the points = offset + f(t)
            auto k = chrono_types::make_shared<ChLinkLockLinActuator>();
            ChVector3d A = V(pa), B = V(pb);
            ChVector3d d = (B - A);
            ChQuaterniond q = QuatZ(d.Length() > 0 ? d : ChVector3d(0, 0, 1));
            k->Initialize(b1, b2, false, ChFrame<>(A, q), ChFrame<>(B, q));
            k->SetDistanceOffset(P(0) < 0 ? d.Length() : P(0));
            k->SetActuatorFunction(s->Fn(fn, 0.0));
            l = k;
            break;
        }
        case 3:
        case 4: {
            if (npts < 2)
                throw std::runtime_error("the curve needs at least two points");
            // curve through the given absolute points, expressed in body B's frame
            std::vector<ChVector3d> cp;
            for (int i = 0; i < npts; i++)
                cp.push_back(b2->GetFrameRefToAbs().TransformPointParentToLocal(ChVector3d(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2])));
            auto line = chrono_types::make_shared<ChLineBSpline>(std::min(3, npts - 1), cp);
            ChFrame<> f1(b1->GetFrameRefToAbs().TransformPointParentToLocal(V(pa)));
            if (type == 3) {
                auto k = chrono_types::make_shared<ChLinkLockPointSpline>();
                k->Initialize(b1, b2, true, f1, ChFrame<>());
                k->SetTrajectory(line);
                l = k;
            } else {
                auto k = chrono_types::make_shared<ChLinkLockTrajectory>();
                k->Initialize(b1, b2, f1.GetPos(), line);
                k->SetTimeLaw(s->Fn(fn, 0.0));
                l = k;
            }
            break;
        }
        default:
            throw std::runtime_error("unknown lock link type");
    }
    s->sys.Add(l);
    return s->AddItem(ItemKind::Joint, 100 + type, l);
    OMP_CATCH(-1)
}

int omp_motor_driveline_add(OmpSys* s, int linear, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                            int s1, int s2, int s3) {
    OMP_TRY
    ChFrame<> fr(V(pos), QuatZ(V(axis)));
    // inner shafts of the motor are tied to external 1D shafts by unit-ratio gears
    auto tie = [&](std::shared_ptr<ChShaft> inner, int ext) {
        if (ext < 0)
            return;
        auto g = chrono_types::make_shared<ChShaftsGear>();
        g->Initialize(inner, s->Shaft(ext));
        g->SetTransmissionRatio(1.0);
        s->sys.Add(g);
    };
    if (!linear) {
        auto m = chrono_types::make_shared<ChLinkMotorRotationDriveline>();
        m->Initialize(s->Frame(ka, ia), s->Frame(kb, ib), fr);
        m->GetInnerShaft1()->SetInertia(1e-9);
        m->GetInnerShaft2()->SetInertia(1e-9);
        s->sys.Add(m);
        tie(m->GetInnerShaft1(), s1);
        tie(m->GetInnerShaft2(), s2);
        return s->AddItem(ItemKind::MotorRot, 10, m);
    }
    auto m = chrono_types::make_shared<ChLinkMotorLinearDriveline>();
    m->Initialize(s->Frame(ka, ia), s->Frame(kb, ib), fr);
    m->GetInnerShaft1Lin()->SetInertia(1e-9);
    m->GetInnerShaft2Lin()->SetInertia(1e-9);
    m->GetInnerShaft2Rot()->SetInertia(1e-9);
    s->sys.Add(m);
    tie(m->GetInnerShaft1Lin(), s1);
    tie(m->GetInnerShaft2Lin(), s2);
    tie(m->GetInnerShaft2Rot(), s3);
    return s->AddItem(ItemKind::MotorLin, 10, m);
    OMP_CATCH(-1)
}

int omp_feeder_add(OmpSys* s, int body, const double pos[3], const double v[6]) {
    OMP_TRY
    auto f = chrono_types::make_shared<ChFeeder>();
    f->SetFeederObject(s->Body(body));
    f->SetFeederVibration(ChFrame<>(V(pos)), v[0], v[1], v[2], v[3], v[4], v[5]);
    s->sys.Add(f);
    return 0;
    OMP_CATCH(-1)
}

int omp_particles_add(OmpSys* s, int n, const double lo[3], const double hi[3], double radius, double density, double friction,
                      double young, int seed, double rolling, double spinning) {
    OMP_TRY
    auto c = chrono_types::make_shared<ChParticleCloud>();
    double m = density * 4.0 / 3.0 * CH_PI * radius * radius * radius;
    c->SetMass(m);
    c->SetInertiaXX(ChVector3d(1, 1, 1) * (0.4 * m * radius * radius));
    auto mat = s->Mat(friction, 0.2, young, rolling, spinning);
    c->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(mat, radius));
    c->EnableCollision(true);
    unsigned int st = (unsigned int)seed * 2654435761u + 12345u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return (st >> 8) / double(1 << 24);
    };
    // jittered lattice (spacing 2.3 r) filling the box from the bottom: no initial overlaps
    double h = 2.3 * radius;
    int nx = std::max(1, (int)((hi[0] - lo[0]) / h)), ny = std::max(1, (int)((hi[1] - lo[1]) / h));
    for (int i = 0; i < n; i++) {
        int ix = i % nx, iy = (i / nx) % ny, iz = i / (nx * ny);
        double j = 0.1 * radius;
        ChVector3d q(lo[0] + radius + ix * h + j * (rnd() - 0.5), lo[1] + radius + iy * h + j * (rnd() - 0.5), lo[2] + radius + iz * h);
        c->AddParticle(ChCoordsys<>(q, QUNIT));
    }
    s->sys.Add(c);
    s->clouds.push_back(c);
    return (int)s->clouds.size() - 1;
    OMP_CATCH(-1)
}

int omp_particles_add_positions(OmpSys* s, int n, const double* positions, double radius, double density, double friction,
                                double young, double rolling, double spinning) {
    OMP_TRY
    auto c = chrono_types::make_shared<ChParticleCloud>();
    double m = density * 4.0 / 3.0 * CH_PI * radius * radius * radius;
    c->SetMass(m);
    c->SetInertiaXX(ChVector3d(1, 1, 1) * (0.4 * m * radius * radius));
    auto mat = s->Mat(friction, 0.2, young, rolling, spinning);
    c->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(mat, radius));
    c->EnableCollision(true);
    for (int i = 0; i < n; i++) {
        ChVector3d q(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
        c->AddParticle(ChCoordsys<>(q, QUNIT));
    }
    s->sys.Add(c);
    s->clouds.push_back(c);
    return (int)s->clouds.size() - 1;
    OMP_CATCH(-1)
}

int omp_particles_get(OmpSys* s, int cloud, double* out, int max) {
    if (cloud < 0 || cloud >= (int)s->clouds.size())
        return 0;
    auto& c = s->clouds[cloud];
    int n = std::min((int)c->GetNumParticles(), max);
    for (int i = 0; i < n; i++) {
        auto p = c->Particle(i).GetPos();
        out[3 * i] = p.x();
        out[3 * i + 1] = p.y();
        out[3 * i + 2] = p.z();
    }
    return n;
}

int omp_particles_get_vel(OmpSys* s, int cloud, double* out, int max) {
    if (cloud < 0 || cloud >= (int)s->clouds.size())
        return 0;
    auto& c = s->clouds[cloud];
    int n = std::min((int)c->GetNumParticles(), max);
    for (int i = 0; i < n; i++) {
        auto v = c->Particle(i).GetPosDt();
        out[3 * i] = v.x();
        out[3 * i + 1] = v.y();
        out[3 * i + 2] = v.z();
    }
    return n;
}

int omp_particles_set_forces(OmpSys* s, int cloud, const double* forces, int n) {
    if (cloud < 0 || cloud >= (int)s->clouds.size())
        return 0;
    auto& c = s->clouds[cloud];
    int count = (int)c->GetNumParticles();
    int k = std::min(count, std::max(0, n));
    for (int i = 0; i < k; i++) {
        static_cast<ChParticle&>(c->Particle(i)).UserForce = ChVector3d(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
    }
    for (int i = k; i < count; i++) {
        static_cast<ChParticle&>(c->Particle(i)).UserForce = ChVector3d(0, 0, 0);
    }
    return k;
}

int omp_body_inertia_add(OmpSys* s, int body, const double offset[3], double mass, const double ixx[3], const double ixy[3]) {
    OMP_TRY
    auto l = chrono_types::make_shared<ChLoadBodyInertia>(s->Body(body), V(offset), mass, V(ixx), V(ixy));
    s->Loads()->Add(l);
    return 0;
    OMP_CATCH(-1)
}

int omp_added_mass_add(OmpSys* s, int body, const double diag[6], int body_frame) {
    OMP_TRY
    ChMatrixDynamic<> M(6, 6);
    M.setZero();
    for (int i = 0; i < 6; i++)
        M(i, i) = diag[i];
    ChBodyAddedMassBlocks blocks{{s->Body(body), M}};
    auto h = chrono_types::make_shared<ChLoadHydrodynamics>(blocks);
    h->SetAddedMassFrame(body_frame ? ChLoadHydrodynamics::AddedMassFrame::BODY : ChLoadHydrodynamics::AddedMassFrame::INERTIAL);
    s->sys.Add(h);
    return 0;
    OMP_CATCH(-1)
}


// ----------------------------------------------------------------- FEM-specific links

int omp_node_slope_add(OmpSys* s, const int* nodes, int n, int body, const double* dir) {
    OMP_TRY
    int made = 0;
    for (int i = 0; i < n; i++) {
        auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzD>(s->nodes.at(nodes[i]));
        if (!nd)
            continue;
        if (nd->IsFixed()) {
            // a fully fixed node already has its slope fixed: the constraint would be redundant
            made++;
            continue;
        }
        auto l = chrono_types::make_shared<ChLinkNodeSlopeFrame>();
        ChVector3d d = dir ? ChVector3d(dir[0], dir[1], dir[2]) : nd->GetSlope1();
        l->Initialize(nd, body >= 0 ? std::static_pointer_cast<ChBodyFrame>(s->Body(body)) : std::static_pointer_cast<ChBodyFrame>(s->Ground()), &d);
        s->sys.Add(l);
        made++;
    }
    if (made == 0)
        throw std::runtime_error("no node with a slope (ANCF cable / beam / shell xyzD node) in the selection");
    return made;
    OMP_CATCH(-1)
}

int omp_node_face_tie(OmpSys* s, int node, int n1, int n2, int n3) {
    OMP_TRY
    auto a = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes.at(node));
    auto b1 = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes.at(n1));
    auto b2 = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes.at(n2));
    auto b3 = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes.at(n3));
    if (a && b1 && b2 && b3) {
        auto l = chrono_types::make_shared<ChLinkNodeFace>();
        l->Initialize(a, b1, b2, b3);
        s->sys.Add(l);
        return 0;
    }
    auto ar = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes.at(node));
    auto r1 = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes.at(n1));
    auto r2 = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes.at(n2));
    auto r3 = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes.at(n3));
    auto l = chrono_types::make_shared<ChLinkNodeFace>();
    if (a && r1 && r2 && r3)
        l->Initialize(a, r1, r2, r3);
    else if (ar && b1 && b2 && b3)
        l->Initialize(ar, b1, b2, b3);
    else if (ar && r1 && r2 && r3)
        l->Initialize(ar, r1, r2, r3);
    else
        throw std::runtime_error("node-to-face tie needs xyz or xyzrot nodes");
    s->sys.Add(l);
    return 0;
    OMP_CATCH(-1)
}

int omp_beam_sleeve_add(OmpSys* s, const int* nodes, int n, int body, const double pos[3]) {
    OMP_TRY
    std::set<ChNodeFEAbase*> sel;
    for (int i = 0; i < n; i++)
        sel.insert(s->nodes.at(nodes[i]).get());
    std::vector<std::shared_ptr<ChElementBeamIGA>> els;
    for (auto& part : s->parts)
        for (auto& e : part.elems)
            if (auto b = std::dynamic_pointer_cast<ChElementBeamIGA>(e)) {
                for (unsigned int k = 0; k < b->GetNumNodes(); k++)
                    if (sel.count(b->GetNode(k).get())) {
                        els.push_back(b);
                        break;
                    }
            }
    if (els.empty())
        throw std::runtime_error("the beam sleeve needs an IGA beam (ChElementBeamIGA) part");
    auto l = chrono_types::make_shared<ChLinkBeamIGAFrame>();
    ChVector3d p = V(pos);
    l->Initialize(els, body >= 0 ? std::static_pointer_cast<ChBodyFrame>(s->Body(body)) : std::static_pointer_cast<ChBodyFrame>(s->Ground()), &p);
    s->sys.Add(l);
    return s->AddItem(ItemKind::Joint, 120, l);
    OMP_CATCH(-1)
}
