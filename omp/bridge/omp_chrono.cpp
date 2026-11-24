// =============================================================================
// omp_chrono — implementation of the flat C API over Project Chrono.
// See omp_chrono.h for the contract. Everything here creates and drives genuine
// Chrono objects; no physics is implemented in this file.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cstdlib>
#include <complex>
#include <cstring>
#include <iostream>
#include <list>
#include <map>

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
#include "chrono/assets/ChVisualModel.h"
#include "chrono/assets/ChVisualShapeTriangleMesh.h"
#include "chrono/assets/ChVisualShapeModelFile.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeSphere.h"
#include "chrono/assets/ChVisualShapeEllipsoid.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChDirectSolverLScomplex.h"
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

#include "chrono_modal/ChModalSolverUndamped.h"
#include "chrono_modal/ChModalSolverDamped.h"
#include "chrono_modal/ChModalDamping.h"
#include "chrono_modal/ChSymGenEigenvalueSolver.h"
#include "chrono_modal/ChUnsymGenEigenvalueSolver.h"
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

std::shared_ptr<ChContactMaterialSMC> SmcMat(double friction, double restitution, double young) {
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetFriction((float)friction);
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

std::shared_ptr<ChContactMaterial> OmpSys::Mat(double friction, double restitution, double young) {
    if (nsc) {
        auto m = chrono_types::make_shared<ChContactMaterialNSC>();
        m->SetFriction((float)friction);
        m->SetRestitution((float)restitution);
        return m;
    }
    return SmcMat(friction, restitution, young);
}

void OmpSys::InitializeSystem() {
    if (sys.IsInitialized())
        return;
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
    std::string p(path);
    if (!p.empty() && p.back() != '/')
        p += '/';
    SetChronoDataPath(p);
    chrono::vehicle::SetVehicleDataPath(p + "vehicle/");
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
    if (fn < 0 || fn >= (int)s->funcs.size())
        return 1.0;
    return s->funcs[fn]->GetVal(t);
}

double omp_function_der(OmpSys* s, int fn, double t) {
    if (fn < 0 || fn >= (int)s->funcs.size())
        return 0.0;
    return s->funcs[fn]->GetDer(t);
}

void omp_function_set_const(OmpSys* s, int fn, double v) {
    if (fn < 0 || fn >= (int)s->funcs.size())
        return;
    if (auto c = std::dynamic_pointer_cast<ChFunctionConst>(s->funcs[fn]))
        c->SetConstant(v);
}

// ---------------------------------------------------------------------------- bodies

int omp_body_add(OmpSys* s, int shape, const double dims[3], const double* pts, int npts, const char* path,
                 int mass_mode, double density, double mass, const double inertia[6], const double pos[3],
                 const double quat[4], const double vel[3], const double angvel[3], int fixed, int collide,
                 double friction, double restitution, double young) {
    OMP_TRY
    std::shared_ptr<ChContactMaterial> mat;
    if (collide)
        mat = s->Mat(friction, restitution, young);
    double rho = density > 0 ? density : 1000.0;
    bool col = collide != 0;
    std::shared_ptr<ChBody> b;
    switch (shape) {
        case 0:
            b = chrono_types::make_shared<ChBodyEasyBox>(dims[0], dims[1], dims[2], rho, true, col, mat);
            break;
        case 1:
            b = chrono_types::make_shared<ChBodyEasySphere>(dims[0], rho, true, col, mat);
            break;
        case 2: {
            ChAxis ax = dims[2] < 0.5 ? ChAxis::X : (dims[2] < 1.5 ? ChAxis::Y : ChAxis::Z);
            b = chrono_types::make_shared<ChBodyEasyCylinder>(ax, dims[0], dims[1], rho, true, col, mat);
            break;
        }
        case 3:
            b = chrono_types::make_shared<ChBodyEasyEllipsoid>(ChVector3d(2 * dims[0], 2 * dims[1], 2 * dims[2]), rho, true, col, mat);
            break;
        case 4: {
            std::vector<ChVector3d> v;
            for (int i = 0; i < npts; i++)
                v.push_back(ChVector3d(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]));
            if (v.size() < 4)
                throw std::runtime_error("convex hull needs at least 4 points");
            b = chrono_types::make_shared<ChBodyEasyConvexHull>(v, rho, true, col, mat);
            break;
        }
        case 5: {
            auto tm = ChTriangleMeshConnected::CreateFromWavefrontFile(path ? path : "", true, true);
            if (!tm)
                throw std::runtime_error(std::string("cannot read OBJ file ") + (path ? path : ""));
            if (dims[0] > 0 && dims[0] != 1.0)
                tm->Transform(VNULL, ChMatrix33<>(dims[0]));
            b = chrono_types::make_shared<ChBodyEasyMesh>(tm, rho, true, true, col, mat, 0.002);
            break;
        }
        case 6:
            b = chrono_types::make_shared<ChBody>();
            b->SetMass(1.0);
            b->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
            break;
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
    return s->AddBody(b);
    OMP_CATCH(-1)
}

void omp_body_get(OmpSys* s, int body, double out[16]) {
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
    double vals[16] = {p.x(), p.y(), p.z(), q.e0(), q.e1(), q.e2(), q.e3(), v.x(),
                       v.y(), v.z(), w.x(), w.y(), w.z(), a.x(), a.y(), a.z()};
    std::memcpy(out, vals, sizeof(vals));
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

void omp_body_get_ext(OmpSys* s, int body, double out[12]) {
    auto b = s->Body(body);
    auto al = b->GetAngAccParent();
    ChVector3d cf(0), ct(0);
    bool contacts_ready = true;
#ifdef OMP_HAVE_MULTICORE
    // Chrono::Multicore fills its body → contact-force map only during a step
    if (s->multicore) {
        auto* dm = static_cast<ChSystemMulticore*>(&s->sys)->data_manager;
        contacts_ready = b->GetIndex() < dm->host_data.ct_body_map.size();
    }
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
}

int omp_body_load(OmpSys* s, int body, int is_torque, const double point[3], const double dir[3], int local, int fn) {
    OMP_TRY
    auto b = s->Body(body);
    unsigned int acc = b->AddAccumulator();
    auto f = s->Fn(fn);
    ChVector3d d = V(dir), pt = V(point);
    bool loc = local != 0;
    s->loads_fn.push_back([b, acc, f, d, pt, loc, is_torque](double t) {
        b->EmptyAccumulator(acc);
        double val = f->GetVal(t);
        if (is_torque)
            b->AccumulateTorque(acc, d * val, loc);
        else
            b->AccumulateForce(acc, d * val, pt, loc);
    });
    return (int)s->loads_fn.size() - 1;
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
    for (auto& sh : s->shafts)
        if (!sh->IsFixed())
            ks += 0.5 * sh->GetInertia() * sh->GetPosDt() * sh->GetPosDt();
    out[0] = ke;
    out[1] = ks;
    out[2] = pe;
    out[3] = s->sys.GetNumContacts();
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
        case 9: mate(chrono_types::make_shared<ChLinkMateOrthogonal>()); break;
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
            break;
        }
        case 18: {
            auto l = chrono_types::make_shared<ChLinkLockPrismatic>();
            lock(l);
            l->LimitZ().SetActive(true);
            l->LimitZ().SetMin(X(0, -1));
            l->LimitZ().SetMax(X(1, 1));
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
            ChVector3d dx(X(0, 1), X(1, 0), X(2, 0));
            ChVector3d z = V(axis).GetNormalized();
            ChVector3d dy = Vcross(z, dx);
            if (dy.Length() < 1e-9)
                dy = Vcross(z, ChVector3d(0, 1, 0));
            l->Initialize(AsBody(fa, "revolute-translational"), AsBody(fb, "revolute-translational"), false, V(pos), z, V(pos2), dx.GetNormalized(), dy.GetNormalized(), true);
            link = l;
            break;
        }
        default:
            throw std::runtime_error("unknown joint type");
    }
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
    return s->AddItem(ItemKind::Tsda, 0, l);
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

int omp_coupling3d_add(OmpSys* s, int type, int ia, int ib, const double pos[3], const double axis[3], const double* p,
                       int np) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto ba = s->Body(ia);
    auto bb = s->Body(ib);
    std::shared_ptr<ChPhysicsItem> obj;
    ChQuaterniond qz = QuatZ(V(axis));
    switch (type) {
        case 0: {
            auto l = chrono_types::make_shared<ChLinkLockGear>();
            l->Initialize(ba, bb, ChFrame<>());
            l->SetFrameShaft1(ChFrame<>(VNULL, qz));
            l->SetFrameShaft2(ChFrame<>(VNULL, qz));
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
            l->SetFrameShaft2(ChFrame<>(VNULL, qz));
            l->SetRadius1(P(0, 0.1));
            l->SetRadius2(P(1, 0.1));
            l->SetEnforcePhase(true);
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
            l->SetRackFrame(ChFrame<>(bb->TransformPointParentToLocal(V(pos)), bb->GetRot().GetConjugate() * mr.GetQuaternion()));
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
    m->Initialize(s->Frame(ka, ia), s->Frame(kb, ib), ChFrame<>(V(pos), QuatZ(V(axis))));
    m->SetMotorFunction(s->Fn(fn, 0.0));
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
    // ChLinkMotorLinear moves along X of the link frame: X = axis
    ChMatrix33<> R;
    R.SetFromAxisX(V(axis), std::abs(V(axis).GetNormalized().z()) < 0.9 ? ChVector3d(0, 0, 1) : ChVector3d(0, 1, 0));
    m->Initialize(s->Frame(ka, ia), s->Frame(kb, ib), ChFrame<>(V(pos), R.GetQuaternion()));
    m->SetMotorFunction(s->Fn(fn, 0.0));
    s->sys.Add(m);
    return s->AddItem(ItemKind::MotorLin, mode, m);
    OMP_CATCH(-1)
}

int omp_hydraulic_add(OmpSys* s, int ia, int ib, const double pa[3], const double pb[3], int fn_input,
                      const double p[7]) {
    OMP_TRY
    auto a = chrono_types::make_shared<ChHydraulicActuator2>();
    auto fin = s->Fn(fn_input, 0.0);
    a->SetInputFunction(fin);
    a->SetPressures(p[0], p[1]);
    a->Cylinder().SetInitialChamberLengths(p[2], p[3]);
    a->Cylinder().SetInitialChamberPressures(p[4], p[5]);
    a->DirectionalValve().SetInitialSpoolPosition(0);
    if (p[6] != 0)
        a->SetInitialLoad(p[6]);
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
    ChFrame<> fr(f->GetPos(), f->GetRot());
    l->Initialize(f, s->Ground(), fr);
    s->sys.Add(l);
    return s->AddItem(ItemKind::Joint, 16, l);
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
    l->Initialize(b, s->Ground(), ChFrame<>(b->GetPos(), b->GetRot()));
    auto pf = chrono_types::make_shared<ChFunctionPositionXYZFunctions>();
    pf->SetFunctionX(s->Fn(fx, 0.0));
    pf->SetFunctionY(s->Fn(fy, 0.0));
    pf->SetFunctionZ(s->Fn(fz, 0.0));
    l->SetPositionFunction(pf);
    auto rf = chrono_types::make_shared<ChFunctionRotationAxis>();
    rf->SetFunctionAngle(s->Fn(fa, 0.0));
    rf->SetAxis(V(axis).GetNormalized());
    l->SetRotationFunction(rf);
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
    auto sh = s->Shaft(shaft);
    out[0] = sh->GetPos();
    out[1] = sh->GetPosDt();
    out[2] = sh->GetPosDt2();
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
                auto c = chrono_types::make_shared<ChShaftsTorsionSpring>();
                c->Initialize(sa, sb);
                c->SetTorsionalStiffness(P(0));
                c->SetTorsionalDamping(P(1));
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
                }
                break;
            }
            case ItemKind::Bushing: {
                auto b = std::dynamic_pointer_cast<ChLoadBodyBody>(it.load);
                if (b) {
                    // force / torque on B, in the bushing frame on B
                    ChVector3d f(0), t(0);
                    if (auto g = std::dynamic_pointer_cast<ChLoadBodyBodyBushingGeneric>(b)) {
                        f = g->GetForce();
                        t = g->GetTorque();
                    } else if (auto sp = std::dynamic_pointer_cast<ChLoadBodyBodyBushingSpherical>(b)) {
                        f = sp->GetForce();
                    }
                    v = {f.x(), f.y(), f.z(), t.x(), t.y(), t.z()};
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
                v = {m->GetMotorAngle(), m->GetMotorAngleDt(), m->GetMotorTorque(), m->GetMotorTorque() * m->GetMotorAngleDt(),
                     m->GetMotorAngleDt2()};
                break;
            }
            case ItemKind::MotorLin: {
                auto m = std::static_pointer_cast<ChLinkMotorLinear>(it.obj);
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
                    case 11: {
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
    mm.assembly = chrono_types::make_shared<ChModalAssembly>();
    s->sys.Add(mm.assembly);  // must belong to the system before meshes are attached
    mm.assembly->SetReductionType(method == 1 ? ChModalAssembly::ReductionType::HERTING : ChModalAssembly::ReductionType::CRAIG_BAMPTON);
    mm.assembly->SetInternalNodesUpdate(true);
    mm.assembly->SetUseLinearInertialTerm(true);
    mm.assembly->SetModalAutomaticGravity(auto_gravity != 0);
    mm.internal = chrono_types::make_shared<ChMesh>();
    mm.boundary = chrono_types::make_shared<ChMesh>();
    mm.internal->SetAutomaticGravity(auto_gravity != 0);
    mm.boundary->SetAutomaticGravity(auto_gravity != 0);
    mm.assembly->AddInternalMesh(mm.internal);
    mm.assembly->AddMesh(mm.boundary);
    mm.nmodes = std::max(1, nmodes);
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
    ChBuilderBeamEuler builder;
    builder.BuildBeam(GetMesh(s, mesh), sec, std::max(nel, 1), V(a), V(b), V(ydir));
    *first_node = (int)s->nodes.size();
    for (auto& n : builder.GetLastBeamNodes())
        s->nodes.push_back(n);
    return (int)builder.GetLastBeamNodes().size();
    OMP_CATCH(-1)
}

int omp_cable_add(OmpSys* s, int mesh, int nel, const double a[3], const double b[3], const double mat[4],
                  int* first_node) {
    OMP_TRY
    auto sec = chrono_types::make_shared<ChBeamSectionCableANCF>();
    sec->SetYoungModulus(mat[0]);
    sec->SetDensity(mat[1]);
    sec->SetDiameter(mat[2]);
    sec->SetRayleighDamping(mat[3]);
    ChBuilderCableANCF builder;
    builder.BuildBeam(GetMesh(s, mesh), sec, std::max(nel, 1), V(a), V(b));
    *first_node = (int)s->nodes.size();
    for (auto& n : builder.GetLastBeamNodes())
        s->nodes.push_back(n);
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
                pl->n_beta_Mx = f(h * G * (Iy + Iz));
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
            builder.BuildBeam(m, sec, spline, ydir);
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
                    R.SetFromAxisX(t, std::abs(t.GetNormalized().Dot(ydir.GetNormalized())) > 0.999 ? ChVector3d(0, 0, 1) : ydir);
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(P(i), R));
                    break;
                }
                case 4: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, std::abs(t.GetNormalized().Dot(ydir.GetNormalized())) > 0.999 ? ChVector3d(0, 0, 1) : ydir);
                    nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), R.GetAxisX(), R.GetAxisY(), R.GetAxisZ());
                    break;
                }
                case 5: {
                    ChMatrix33<> R;
                    R.SetFromAxisX(t, std::abs(t.GetNormalized().Dot(ydir.GetNormalized())) > 0.999 ? ChVector3d(0, 0, 1) : ydir);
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
            double J = Iy + Iz;
            auto sec = chrono_types::make_shared<ChBeamSectionTimoshenkoAdvancedGeneric>(E * A, G * J, E * Iy, E * Iz, k * G * A, k * G * A, dc, 0, 0, 0, 0, 0,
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
            K(3, 3) = G * (Iy + Iz);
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
                    mrot.SetFromAxisX(nb->Frame().GetPos() - na->Frame().GetPos(), ydir);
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
                    mrot.SetFromAxisX(nb->Frame().GetPos() - na->Frame().GetPos(), ydir);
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
                    x->SetDimensions(L, circ ? wy : wz, wy);
                    x->SetMaterial(amat);
                    x->SetAlphaDamp(damping);
                    el = x;
                    break;
                }
                case 5: {
                    auto c = nd[C(e, 2)];
                    auto x = chrono_types::make_shared<ChElementBeamANCF_3333>();
                    x->SetNodes(std::static_pointer_cast<ChNodeFEAxyzDD>(a), std::static_pointer_cast<ChNodeFEAxyzDD>(b), std::static_pointer_cast<ChNodeFEAxyzDD>(c));
                    x->SetDimensions(L, circ ? wy : wz, wy);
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
            double dx = 0.5 * ((P(C(e, 1)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 3 % npe))).Length());
            double dy = npe >= 4 ? 0.5 * ((P(C(e, 3)) - P(C(e, 0))).Length() + (P(C(e, 2)) - P(C(e, 1))).Length()) : dx;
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
        std::vector<std::shared_ptr<ChNodeFEAbase>> nd(nnodes);
        for (int i = 0; i < nnodes; i++) {
            if (code == 46)
                nd[i] = chrono_types::make_shared<ChNodeFEAxyzDDD>(P(i), ChVector3d(1, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1));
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
                                x->SetFriction(M(7, 10.0));
                                x->SetDilatancy(M(8, 0.0));
                                x->SetDPType(3);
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
                    x->SetDimensions((P(C(e, 1)) - P(C(e, 0))).Length(), (P(C(e, 3)) - P(C(e, 0))).Length(), (P(C(e, 4)) - P(C(e, 0))).Length());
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
    OMP_TRY
    auto m = GetMesh(s, mesh);
    auto mat = s->Mat(friction, 0.2, young);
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

int omp_mp_contact(OmpSys* s, int solid, int type, double radius, double friction, double young) {
    OMP_TRY
    if (solid < 0 || solid >= (int)s->mp.size())
        throw std::runtime_error("bad multiphysics part");
    auto& m = s->mp[solid];
    if (!m.df)
        throw std::runtime_error("contact needs a deforming multiphysics part (thermo-elastic, St. Venant or Neo-Hookean)");
    auto mat = s->Mat(friction, 0.2, young);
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
    return 0;
    OMP_CATCH(-1)
}

int omp_fe_part_stress(OmpSys* s, int part, double* out, int max) {
    if (part < 0 || part >= (int)s->parts.size())
        return 0;
    auto& p = s->parts[part];
    int n = std::min((int)p.elems.size(), max);
    for (int i = 0; i < n; i++) {
        double vm = 0;
        try {
            auto& e = p.elems[i];
            if (auto t4 = std::dynamic_pointer_cast<ChElementTetraCorot_4>(e))
                vm = t4->GetStress().GetEquivalentVonMises();
            else if (auto t10 = std::dynamic_pointer_cast<ChElementTetraCorot_10>(e))
                vm = t10->GetStress(0.25, 0.25, 0.25, 0.25).GetEquivalentVonMises();
            else if (auto h8 = std::dynamic_pointer_cast<ChElementHexaCorot_8>(e))
                vm = h8->GetStress(0, 0, 0).GetEquivalentVonMises();
            else if (auto h20 = std::dynamic_pointer_cast<ChElementHexaCorot_20>(e))
                vm = h20->GetStress(0, 0, 0).GetEquivalentVonMises();
        } catch (...) {
        }
        out[i] = vm;
    }
    return n;
}

// Peak stress of an IGA beam part from the cut force N (x) and the moment about the section z
// axis at the first Gauss point of every element: max |N/A ± Mz c/I|.
double omp_beam_stress(OmpSys* s, int part, double c, double area, double inertia) {
    if (part < 0 || part >= (int)s->parts.size())
        return std::nan("");
    double mx = 0;
    bool any = false;
    for (auto& e : s->parts[part].elems) {
        auto b = std::dynamic_pointer_cast<ChElementBeamIGA>(e);
        if (!b || b->GetStressN().empty() || b->GetStressM().empty())
            continue;
        any = true;
        double sn = b->GetStressN()[0].x() / area;
        double sb = b->GetStressM()[0].z() * c / inertia;
        mx = std::max(mx, std::max(std::abs(sn + sb), std::abs(sn - sb)));
    }
    return any ? mx : std::nan("");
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
    // ANCF nodes: the position is fixed, the slope (gradient) stays free (a pin)
    if (auto d = std::dynamic_pointer_cast<ChNodeFEAxyzD>(n))
        d->SetSlope1Fixed(false);
}

int omp_node_attach(OmpSys* s, int node, int body) {
    OMP_TRY
    if (node < 0 || node >= (int)s->nodes.size())
        throw std::runtime_error("invalid node id");
    auto b = s->Body(body);
    auto& nb = s->nodes[node];
    if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nb)) {
        auto l = chrono_types::make_shared<ChLinkMateFix>();
        l->Initialize(nr, b, ChFrame<>(nr->GetPos(), QUNIT));
        s->sys.Add(l);
        return s->AddItem(ItemKind::NodeLink, 0, l);
    }
    if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        auto l = chrono_types::make_shared<ChLinkNodeFrame>();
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
        s->loads_fn.push_back([nr, fun, F](double t) { nr->SetForce(nr->GetForce() + F * fun->GetVal(t)); });
    } else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nb)) {
        s->loads_fn.push_back([nx, fun, F](double t) { nx->SetForce(nx->GetForce() + F * fun->GetVal(t)); });
    } else {
        throw std::runtime_error("forces need nodes with a position degree of freedom");
    }
    s->loaded_nodes.insert(node);
    return (int)s->loads_fn.size() - 1;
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
        model->SetAutomaticGravity(grav);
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
    s->loads_fn.push_back([df, nd, fun, F](double t) {
        auto& d = df->NodeData(nd);
        d.SetLoad(d.GetLoad() + F * fun->GetVal(t));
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
                auto& ms = GetMp(s, m.solid);
                double sum[3] = {0, 0, 0};
                ChVectorDynamic<> Fi;
                for (size_t e = 0; e < m.fel.size(); e++) {
                    if (!MpElementLoads(ms, m.fel[e], Fi))
                        return 0;
                    int nn = (int)m.fel[e]->GetNumNodes();
                    for (int k : m.loc[e]) {
                        if (m.kind == 0) {
                            // temperature block first (thermal and thermo-elastic parts)
                            if (k < Fi.size())
                                sum[0] -= Fi(k);
                        } else {
                            int o = ms.tf ? nn + 3 * k : 3 * k;
                            if (o + 2 < Fi.size())
                                for (int c = 0; c < 3; c++)
                                    sum[c] -= Fi(o + c);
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
                double sum[3] = {0, 0, 0};
                ChVectorDynamic<> Fi;
                for (size_t e = 0; e < m.el.size(); e++) {
                    auto& el = m.el[e];
                    Fi.setZero(el->GetNumCoordsPosLevel());
                    el->ComputeInternalForces(Fi);
                    // offset of every node in the element vector
                    std::vector<unsigned int> off(el->GetNumNodes() + 1, 0);
                    for (unsigned int k = 0; k < el->GetNumNodes(); k++)
                        off[k + 1] = off[k] + el->GetNodeNumCoordsPosLevel(k);
                    for (int k : m.loc[e])
                        if ((int)off[k] + 2 < Fi.size())
                            for (int c = 0; c < 3; c++)
                                sum[c] -= Fi((int)off[k] + c);
                }
                out[0] = sum[0];
                out[1] = sum[1];
                out[2] = sum[2];
                return 3;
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
    if (s->multicore)
        return;  // ChSystemMulticore: its own half-implicit time stepping
    switch (type) {
        case 1: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT); break;
        case 2: s->sys.SetTimestepperType(ChTimestepper::Type::HHT); break;
        case 3: s->sys.SetTimestepperType(ChTimestepper::Type::NEWMARK); break;
        default: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED); break;
    }
    if (auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper())) {
        if (max_iters > 0)
            ti->SetMaxIters(max_iters);
        if (abs_tol > 0)
            ti->SetAbsTolerances(abs_tol, 1e2);
        ti->SetStepControl(false);
    }
    if (auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(s->sys.GetTimestepper())) {
        hht->SetAlpha(-0.2);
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
    // global defaults used by every collision model created afterwards
    ChCollisionModel::SetDefaultSuggestedEnvelope(envelope > 0 ? envelope : 0.03);
    ChCollisionModel::SetDefaultSuggestedMargin(margin > 0 ? margin : 0.01);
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

void omp_set_solver(OmpSys* s, int kind) {
    s->solver_kind = kind;
    if (s->multicore)
        return;  // ChSystemMulticore: its own iterative solver (APGD for NSC)
#ifdef OMP_HAVE_PARDISOMKL
    if (kind == 6) {
        // Intel oneMKL Pardiso (Chrono::PardisoMKL): fast multithreaded sparse direct solver
        auto solver = chrono_types::make_shared<ChSolverPardisoMKL>();
        solver->UseSparsityPatternLearner(true);
        solver->LockSparsityPattern(false);
        s->sys.SetSolver(solver);
        return;
    }
#endif
#if !defined(OMP_HAVE_PARDISOMKL) && defined(__APPLE__)
    if (kind == 6) {
        // Apple Silicon: Accelerate's multithreaded sparse QR in place of Intel oneMKL Pardiso
        auto solver = MakeAccelerateSolver();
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
        solver->EnableWarmStart(true);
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
        solver->SetMaxIterations(300);
        solver->SetTolerance(1e-10);
        solver->EnableWarmStart(true);
        s->sys.SetSolver(solver);
        return;
    }
    std::shared_ptr<ChDirectSolverLS> solver;
    if (kind == 1)
        solver = chrono_types::make_shared<ChSolverSparseQR>();
    else
        solver = chrono_types::make_shared<ChSolverSparseLU>();
    solver->UseSparsityPatternLearner(true);
    solver->LockSparsityPattern(false);
    s->sys.SetSolver(solver);
}

static void ReduceModal(OmpSys* s) {
    bool any = false;
    for (auto& mm : s->modal)
        any |= !mm.reduced;
    if (!any)
        return;
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    for (auto& mm : s->modal) {
        if (mm.reduced)
            continue;
        auto eig = chrono_types::make_shared<ChUnsymGenEigenvalueSolverKrylovSchur>();
        ChModalSolverUndamped<ChUnsymGenEigenvalueSolverKrylovSchur> solver(mm.nmodes, 1e-5, true, false, eig);
        ChModalDampingRayleigh damping(mm.alpha, mm.beta);
        mm.assembly->DoModalReduction(solver, damping);
        mm.reduced = true;
    }
}

int omp_initialize(OmpSys* s) {
    OMP_TRY
    s->VehicleSync(s->sys.GetChTime());
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    return 0;
    OMP_CATCH(-1)
}

int omp_step(OmpSys* s, double h) {
    OMP_TRY
    // vehicle subsystems (driver, terrain, tires, powertrain) are synchronized at the current
    // time and advanced before the multibody step, as in the Chrono::Vehicle demos
    PeriSetup(s);
    s->VehicleSync(s->sys.GetChTime());
    s->ApplyTimeLoads(s->sys.GetChTime() + h);
    s->VehicleAdvance(h);
    int r = s->sys.DoStepDynamics(h);
    (void)r;
    return 0;
    OMP_CATCH(-1)
}

int omp_static(OmpSys* s, int nonlinear) {
    OMP_TRY
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
    bool ok = nonlinear ? s->sys.DoStaticNonlinear(20) : s->sys.DoStaticLinear();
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

// Undamped constrained eigenproblem (-w^2 M + K) x = 0, Cq x = 0, built from the assembly exactly as in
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
    scaling = n_vars > 0 ? -scaling / n_vars : 1.0;
    if (scaling == 0)
        scaling = 1.0;
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (it.row() >= n_vars || it.col() >= n_vars)
                it.valueRef() *= -scaling;
    A.makeCompressed();
    B.makeCompressed();
    if (n_vars < 40) {
        // Small problem: iterative Krylov-Schur needs n >> nev, use a dense QZ decomposition of the
        // same Chrono matrices instead (infinite eigenvalues from the constraint rows are discarded).
        Eigen::MatrixXd Ad = Eigen::MatrixXd(A), Bd = Eigen::MatrixXd(B);
        Eigen::GeneralizedEigenSolver<Eigen::MatrixXd> ges(Ad, Bd, true);
        auto alphas = ges.alphas();
        auto betas = ges.betas();
        Eigen::MatrixXcd Vv = ges.eigenvectors();
        std::vector<std::pair<double, int>> fin;
        for (int i = 0; i < (int)betas.size(); i++) {
            if (std::abs(betas(i)) < 1e-12 * std::max(1.0, std::abs(alphas(i).real())))
                continue;
            std::complex<double> lam = alphas(i) / betas(i);
            if (!std::isfinite(lam.real()))
                continue;
            fin.push_back({lam.real(), i});
        }
        std::sort(fin.begin(), fin.end(), [](auto& a, auto& b) { return std::abs(a.first) < std::abs(b.first); });
        int found = std::min<int>(nmodes, (int)fin.size());
        eigvals.resize(found);
        eigvects.resize(n_vars, found);
        for (int k = 0; k < found; k++) {
            eigvals(k) = fin[k].first;
            for (int r = 0; r < n_vars; r++)
                eigvects(r, k) = Vv(r, fin[k].second).real();
        }
        if (descriptor_bkp) {
            assembly.GetSystem()->SetSystemDescriptor(descriptor_bkp);
            assembly.Setup();
        }
        return;
    }
    auto solver = chrono_types::make_shared<ChSymGenEigenvalueSolverKrylovSchur>();
    solver->max_iterations = 5000;
    solver->verbose = verbose;
    int nm = std::max(1, std::min(nmodes, n_vars - 1));
    std::list<std::pair<int, double>> req{{nm, ChSymGenEigenvalueSolver::GetOptimalShift(1e-5)}};
    ChMatrixDynamic<double> ev;
    ChVectorDynamic<double> ew;
    int found = modal::Solve<>(*solver, A, B, ev, ew, req, false, n_vars);
    found = std::min<int>(found, (int)ew.size());
    std::vector<int> idx(found);
    for (int i = 0; i < found; i++)
        idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return std::abs(ew(a)) < std::abs(ew(b)); });
    eigvals.resize(found);
    eigvects.resize(ev.rows(), found);
    for (int i = 0; i < found; i++) {
        eigvals(i) = ew(idx[i]);
        eigvects.col(i) = ev.col(idx[i]);
    }
    if (descriptor_bkp) {
        assembly.GetSystem()->SetSystemDescriptor(descriptor_bkp);
        assembly.Setup();
    }
}

int omp_modal_solve(OmpSys* s, int nmodes, int damped, double* freq, double* damping_ratio) {
    OMP_TRY
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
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
    if (damped) {
        auto factorization = chrono_types::make_shared<ChSolverSparseComplexLU>();
        auto eig = chrono_types::make_shared<ChUnsymGenEigenvalueSolverKrylovSchur>(factorization);
        eig->max_iterations = 5000;
        eig->verbose = verbose;
        ChModalSolverDamped solver(nmodes, 1e-5, true, verbose, eig);
        ChVectorDynamic<std::complex<double>> eigvals;
        solver.Solve(assembly, s->eigvects, eigvals, f, zeta);
    } else {
        // Same steps as ChModalSolverUndamped::Solve(assembly, ...), but without merging repeated
        // eigenvalues ("uniquify"), so that degenerate pairs (e.g. symmetric bending) are both kept.
        ChMatrixDynamic<double> ev;
        ChVectorDynamic<double> eigvals;
        UndampedSolve(assembly, nmodes, verbose, ev, eigvals);
        f.resize(eigvals.size());
        for (int i = 0; i < eigvals.size(); i++)
            f(i) = ChSymGenEigenvalueSolver::GetNaturalFrequency(eigvals(i));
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

int omp_modal_show(OmpSys* s, int mode, double amplitude, double phase) {
    OMP_TRY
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

int omp_freq_response(OmpSys* s, const double* freqs, int nf, double eta) {
    OMP_TRY
    if (s->multicore)
        throw std::runtime_error("the frequency-domain study needs the standard Chrono system (Run Setup → Multicore: Off)");
    double t_orig = s->sys.GetChTime();
    // springs and dampers supply their stiffness / damping Jacobians only when flagged stiff
    for (auto& l : s->sys.GetLinks()) {
        if (auto t = std::dynamic_pointer_cast<ChLinkTSDA>(l))
            t->IsStiff(true);
        else if (auto r = std::dynamic_pointer_cast<ChLinkRSDA>(l))
            r->IsStiff(true);
    }
    s->ApplyTimeLoads(t_orig);
    s->InitializeSystem();
    PeriSetup(s);
    ReduceModal(s);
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
    int n = (int)M.rows(), m = (int)Cq.rows();
    if (n != nv)
        throw std::runtime_error("frequency response: inconsistent number of DOF (" + std::to_string(n) + " vs " + std::to_string(nv) + ")");
    // constraint rows scaled to the stiffness level (conditioning), as in the modal solve
    double kscale = 0;
    for (int i = 0; i < n; i++)
        kscale += std::abs(K.coeff(i, i)) + std::abs(M.coeff(i, i));
    kscale = n > 0 && kscale > 0 ? kscale / n : 1.0;
    using C = std::complex<double>;
    using SpC = Eigen::SparseMatrix<C, Eigen::ColMajor>;
    std::vector<Eigen::Triplet<C>> base;  // pattern of the KKT matrix (values per frequency)
    auto add = [&](const ChSparseMatrix& A, int r0_, int c0_, std::vector<Eigen::Triplet<double>>& out) {
        for (int k = 0; k < A.outerSize(); ++k)
            for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
                out.emplace_back(r0_ + (int)it.row(), c0_ + (int)it.col(), it.value());
    };
    std::vector<Eigen::Triplet<double>> tK, tM, tR, tC;
    add(K, 0, 0, tK);
    add(M, 0, 0, tM);
    add(Rd, 0, 0, tR);
    add(Cq, n, 0, tC);
    std::vector<double> omega(nf);
    for (int k = 0; k < nf; k++)
        omega[k] = 2.0 * CH_PI * freqs[k];
    auto kkt = [&](double w) {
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
    };
    Eigen::VectorXcd rhs = Eigen::VectorXcd::Zero(n + m);
    rhs.head(n) = F;
    s->eigvects.resize(n, nf);
    s->resp_omega = omega;
    // frequencies are independent: solve them in parallel, each thread reusing its symbolic
    // factorization (the sparsity pattern is the same at every frequency)
    int nthreads = std::max(1, std::min<int>(nf, (int)std::thread::hardware_concurrency()));
    std::vector<std::string> errors(nthreads);
    std::vector<std::thread> pool;
    for (int th = 0; th < nthreads; th++) {
        pool.emplace_back([&, th]() {
            try {
                Eigen::SparseLU<SpC, Eigen::COLAMDOrdering<int>> lu;
                bool analyzed = false;
                for (int k = th; k < nf; k += nthreads) {
                    if (s->Cancelled())
                        return;
                    SpC A = kkt(omega[k]);
                    if (!analyzed) {
                        lu.analyzePattern(A);
                        analyzed = true;
                    }
                    lu.factorize(A);
                    if (lu.info() != Eigen::Success)
                        throw std::runtime_error("the linearized system is singular at " + std::to_string(freqs[k]) +
                                                 " Hz (redundant constraints, or a free rigid-body motion without damping at 0 Hz)");
                    Eigen::VectorXcd x = lu.solve(rhs);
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
    return n;
    OMP_CATCH(-1)
}

int omp_freq_show(OmpSys* s, int k, double phase, double scale) {
    OMP_TRY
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
        s->sys.Add(m);
        tie(m->GetInnerShaft1(), s1);
        tie(m->GetInnerShaft2(), s2);
        return s->AddItem(ItemKind::MotorRot, 10, m);
    }
    auto m = chrono_types::make_shared<ChLinkMotorLinearDriveline>();
    m->Initialize(s->Frame(ka, ia), s->Frame(kb, ib), fr);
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
                      double young, int seed) {
    OMP_TRY
    auto c = chrono_types::make_shared<ChParticleCloud>();
    double m = density * 4.0 / 3.0 * CH_PI * radius * radius * radius;
    c->SetMass(m);
    c->SetInertiaXX(ChVector3d(1, 1, 1) * (0.4 * m * radius * radius));
    auto mat = s->Mat(friction, 0.2, young);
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
