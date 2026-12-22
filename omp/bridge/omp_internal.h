// Internal state of the omp_chrono bridge, shared across its translation units.
#ifndef OMP_INTERNAL_H
#define OMP_INTERNAL_H

#include "omp_chrono.h"

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChContactMaterial.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/functions/ChFunction.h"
#include "chrono/solver/ChConstraint.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAbase.h"
#include "chrono/fea/ChElementBase.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChFEModel.h"
#include "chrono/fea/multiphysics/ChFieldElement.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono_modal/ChCmsAssembly.h"
#include "chrono/physics/ChParticleCloud.h"
#include "chrono/input_output/ChCheckpointBlock.h"

namespace chrono {
namespace peridynamics {
class ChPeridynamics;
class ChMatterPeriBase;
}  // namespace peridynamics
namespace fea {
class ChFEModelDeformation;
class ChFEModelThermoDeformation;
}  // namespace fea
}  // namespace chrono

namespace omp {

using namespace chrono;
using namespace chrono::fea;

enum class NodeKind : uint8_t {
    Other = 0,
    Xyz = 1,     // ChNodeFEAxyz and subclasses (ChNodeFEAxyzD / DD / DDD)
    XyzRot = 2,  // ChNodeFEAxyzrot
    XyzP = 3,    // ChNodeFEAxyzP (scalar field)
};

enum class ItemKind {
    Joint,
    Tsda,
    Rsda,
    MotorRot,
    MotorLin,
    Hydraulic,
    ShaftCouple,
    ShaftBody,
    NodeLink,
    Bushing,
    Coupling3d,
    Gearbox,
    BodyLaw,
};

struct Item {
    ItemKind kind;
    int subtype = 0;
    std::shared_ptr<ChPhysicsItem> obj;
    std::shared_ptr<ChFunction> fn;
    std::shared_ptr<ChShaft> sa, sb;
    std::shared_ptr<ChLoadBase> load;
    double k = 0, c = 0, phase = 0;
    std::shared_ptr<double> backlash_m;
};

struct MpSolid {
    int mode = 0;
    int etype = 0;
    bool hyperelastic = false;
    std::shared_ptr<ChFieldTemperature> tf;
    std::shared_ptr<ChFieldDisplacement3D> df;
    std::shared_ptr<ChFEModel> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::vector<std::shared_ptr<ChFieldElement>> elems;
    std::set<int> loaded;
};

struct FePart {
    int code = 0;
    std::shared_ptr<ChMesh> mesh;
    std::vector<std::shared_ptr<ChElementBase>> elems;
};

struct ModalMesh {
    std::shared_ptr<chrono::modal::ChCmsAssembly> assembly;
    std::shared_ptr<ChMesh> internal, boundary;
    int nmodes = 8;
    int method = 0;
    double alpha = 0, beta = 0;
    double modal_zeta = 0.0;
    bool reduced = false;
};

// Output monitor on boundary nodes (omp_monitor_add): reaction forces of fixed FE nodes, heat flow of
// fixed-temperature nodes, torque on the ground shaft.
struct Monitor {
    int kind = 0;   // 0 mp heat flow, 1 mp reaction force, 2 FE node reaction force, 3 shaft reaction torque
    int solid = -1;  // mp part (kinds 0, 1) or shaft id (kind 3)
    std::vector<std::shared_ptr<ChFieldElement>> fel;
    std::vector<std::shared_ptr<ChElementBase>> el;
    std::vector<std::shared_ptr<ChMesh>> el_mesh;  // mesh containing each element in el (kind 2)
    std::vector<std::vector<int>> loc;  // per element: local indices of the monitored nodes
};

struct VehicleBase;  // defined in omp_vehicle.cpp
struct TdpfState;    // defined in omp_chrono_c1.cpp
struct SensorState;  // defined in omp_chrono_c1.cpp

// ChSystemSMC exposing the (protected) one-time initialization of physics items, needed
// before a modal or static analysis so FEA elements record their reference configuration.
class OmpChSystemSMC : public ChSystemSMC {
  public:
    using ChSystem::Initialize;
};
// ChSystemNSC: non-smooth (complementarity) contact, solved by VI solvers
class OmpChSystemNSC : public ChSystemNSC {
  public:
    using ChSystem::Initialize;
};

}  // namespace omp

struct OmpFreqJob;  // linearized matrices of a frequency response in progress (omp_modal_freq.cpp)

// Fast in-memory binary checkpoint (ChState / ChStateDelta / reactions / internal state blocks)
// replacing ASCII string serialization for strong-FSI sub-iterations.
struct OmpFastState {
    bool valid = false;
    bool init_acc_done = false;
    double time = 0.0;
    unsigned int np = 0;
    unsigned int nv = 0;
    chrono::ChState x;
    chrono::ChStateDelta v;
    chrono::ChStateDelta a;
    chrono::ChVectorDynamic<double> L_saved;
    int ts_type = -1;
    std::vector<chrono::ChCheckpointEntry> internal_entries;
    std::vector<chrono::ChCheckpointEntry> ts_entries;
};

// Per-OmpSys adaptive-stepping, frozen-Jacobian, plasticity-tracking, and fast-checkpoint state.
// Owned directly by OmpSys via std::unique_ptr<OmpAdaptState> (zero global mutex / map lookup per step).
struct OmpAdaptState {
    bool auto_jacobian = false;
    bool step_control = false;
    bool init_acc_done = false;
    double last_jac_h = 0.0;
    uint64_t total_steps = 0;
    uint64_t total_factorizations = 0;
    double curr_max_peeq = 0.0;
    double last_plastic_inc = 0.0;
    std::map<int, double> mp_contact_radius;
    OmpFastState fast_state;
};

struct OmpSys {
    // the Chrono system (smooth SMC or non-smooth NSC contact, chosen at creation)
    std::unique_ptr<chrono::ChSystem> owned;
    chrono::ChSystem& sys;
    bool nsc = false;
    // slender boxes collide as compounds of segments (omp_set_collision_split): set when curved shapes can touch them
    bool split_boxes = false;
    // Chrono::Multicore system (ChSystemMulticoreSMC / NSC): parallel collision detection and
    // iterative solver for rigid-body / contact dominated models
    bool multicore = false;
    // worker thread budget of this system (initialized from omp_create_ex; >= 1)
    int threads = 1;
    // per-system collision envelope / margin configuration (avoids mutating Chrono's static global defaults)
    bool user_envelope = false;
    bool user_margin = false;
    double default_envelope = 0.0;  // SMC: 0.0 m, NSC: 0.03 m (matches ChSystemSMC / ChSystemNSC)
    double default_margin = 0.01;   // 0.01 m for both SMC and NSC
    // true if any multiphysics FEA part has a J2 elastoplastic material (gates per-step ComputeMaxPlasticStrain)
    bool has_plasticity = false;
    bool plasticity_checked = false;
    // per-system adaptive stepping, frozen-Jacobian, plasticity tracking, and binary checkpoint state
    std::unique_ptr<OmpAdaptState> adapt;
    // Chrono::Multicore NSC: the time at which the per-body contact forces (Fc) were computed last
    double nsc_forces_time = -1e300;
    std::string err;
    std::vector<std::shared_ptr<chrono::ChFunction>> funcs;
    std::vector<std::shared_ptr<chrono::ChBody>> bodies;
    std::vector<uint8_t> body_is_aux_ref;  // parallel to bodies: 1 if ChBodyAuxRef, 0 otherwise
    std::shared_ptr<chrono::ChBody> ground;
    std::vector<std::shared_ptr<chrono::ChShaft>> shafts;
    std::vector<omp::Item> items;
    std::vector<std::shared_ptr<chrono::fea::ChMesh>> meshes;
    std::vector<int> mesh_modal;  // index into modal or -1
    std::vector<omp::ModalMesh> modal;
    std::vector<std::shared_ptr<chrono::fea::ChNodeFEAbase>> nodes;
    std::vector<omp::NodeKind> node_kinds;  // parallel to nodes: pre-classified concrete node type
    std::vector<omp::FePart> parts;
    std::vector<omp::MpSolid> mp;
    std::vector<omp::Monitor> monitors;
    std::shared_ptr<chrono::ChLoadContainer> loads;
    std::vector<std::function<void(double)>> prestep;
    std::vector<std::function<void(double)>> loads_fn;
    std::set<int> loaded_nodes;
    // external nodal forces set between steps by a co-simulation (CFD fluid loads: omp_nodes_ext_force), node -> force
    std::map<int, chrono::ChVector3d> ext_force;
    // external nodal torques of a co-simulation (absolute frame), xyzrot nodes
    std::map<int, chrono::ChVector3d> ext_torque;
    bool ext_force_fn = false;
    // solver kind (omp_set_solver): iterative rigid-system VI solvers need explicit spring forces
    int solver_kind = 0;
    // base iteration count of a VI solver (0: direct solver)
    int vi_iterations = 0;
    // upper limit of the iterations per step of a VI solver (0: none); set by models that need fewer (tracked vehicles)
    int vi_iteration_cap = 0;
    // which factorization the default direct solver used and why (omp_solver_note; formatted lazily)
    mutable std::string solver_note;
    mutable std::string solver_note_suffix;
    // one-sided end-stop constraints of the joints with limits (lower, upper), and those that
    // carried a reaction in the last static solve (kept in a following modal / frequency analysis)
    std::vector<chrono::ChConstraint*> limits;
    std::set<chrono::ChConstraint*> engaged_limits;
    std::vector<std::shared_ptr<omp::VehicleBase>> vehicles;
    std::shared_ptr<omp::TdpfState> tdpf;      // HydroChrono TDPF FSI state (omp_chrono_c1.cpp)
    std::shared_ptr<omp::SensorState> sensor;  // Chrono::Sensor manager & sensors (omp_chrono_c1.cpp)
    std::string state;         // in-memory checkpoint of omp_state_save (ChCheckpointASCII stream)
    bool state_saved = false;
    std::vector<std::shared_ptr<chrono::ChParticleCloud>> clouds;
    struct Peri {
        std::shared_ptr<chrono::peridynamics::ChPeridynamics> peri;
        std::shared_ptr<chrono::peridynamics::ChMatterPeriBase> matter;
        int bonds0 = -1;  // bond count right after the initial bonding
    };
    std::vector<Peri> peris;
    bool peri_bonded = false;
    // modal
    chrono::ChVector3d modal_spin = chrono::ChVector3d(0.0, 0.0, 0.0);
    // last step size passed to omp_step (read by rate/viscoelastic 3D multiphysics materials)
    double step_dt = 0.0;
    chrono::ChMatrixDynamic<std::complex<double>> eigvects;
    // frequency response: angular frequencies of the columns of `eigvects` (omp_freq_response)
    std::vector<double> resp_omega;
    std::shared_ptr<OmpFreqJob> freq_job;
    chrono::ChState x0;
    bool have_x0 = false;
    // Multiplies the external loads of the load functions (forces and torques on bodies and nodes): the load factor of
    // an arc-length static analysis (omp_arclength_solve), 1 otherwise
    double load_scale = 1.0;
    // arc-length static analysis: gravity at load factor 1, and the load factor, state and reactions of every converged
    // point of the equilibrium path (omp_arclength_show)
    chrono::ChVector3d path_g0;
    std::vector<double> path_lambda;
    std::vector<chrono::ChState> path_x;
    std::vector<chrono::ChVectorDynamic<>> path_L;
    // Linear static analysis (omp_static without nonlinear): the state before (x0) and after (x1) the solve.
    // While `on`, the read-outs of element forces (reaction monitors, section forces) return the linear force
    // K(x0)·(x1 − x0) of the solved system instead of the nonlinear element forces at the displaced state; cleared
    // by every step, nonlinear static solve and state change (see LinearEval in omp_chrono.cpp)
    struct LinStatic {
        bool on = false;
        chrono::ChState x0, x1;
        chrono::ChStateDelta v;
        double t = 0;
    } lin;
    // cancel flag of the run (omp_set_cancel; the caller's AtomicBool), polled by long solves
    const std::atomic<unsigned char>* cancel = nullptr;
    bool Cancelled() const { return cancel && cancel->load(std::memory_order_relaxed) != 0; }

    OmpSys(bool nsc, bool multicore);
    ~OmpSys();
    // contact material of the system's contact method (friction, restitution, SMC Young's modulus; rolling and spinning
    // friction coefficients [m], 0 = off)
    std::shared_ptr<chrono::ChContactMaterial> Mat(double friction, double restitution, double young, double rolling = 0,
                                                   double spinning = 0);
    // one-time ChSystem::Initialize (protected in ChSystem)
    void InitializeSystem();
    std::shared_ptr<chrono::ChBody> Ground();
    std::shared_ptr<chrono::ChBody> Body(int id);
    std::shared_ptr<chrono::ChBodyFrame> Frame(int kind, int id);
    std::shared_ptr<chrono::ChFunction> Fn(int id, double fallback = 1.0);
    std::shared_ptr<chrono::ChShaft> Shaft(int id);
    std::shared_ptr<chrono::ChLoadContainer> Loads();
    int AddItem(omp::ItemKind k, int sub, std::shared_ptr<chrono::ChPhysicsItem> obj);
    int AddBody(std::shared_ptr<chrono::ChBody> b);
    void SyncBodyFlags();
    bool BodyIsAuxRef(int id);
    int AddNode(std::shared_ptr<chrono::fea::ChNodeFEAbase> n, omp::NodeKind kind);
    void SyncNodeKinds();
    omp::NodeKind NodeKindOf(int id);
    void ApplyTimeLoads(double t);
    void VehicleSync(double t);
    void VehicleAdvance(double h);
};

// sparse direct solver on Apple Accelerate (null when not built on macOS); kind 0: QR, 1: LDL^T of the
// lower triangle of a symmetric matrix, 2: LU (macOS 15.5 and later, else QR: AccelerateHasLU)
namespace chrono {
class ChDirectSolverLS;
}
std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver(int kind = 0);
bool AccelerateHasLU();

// A sparse factorization used by the default direct solver (omp_chrono.cpp). Factor returns false when the
// factorization failed and prints nothing; Solve gives x = A⁻¹·b of the last successful Factor.
struct OmpSparseFactor {
    virtual ~OmpSparseFactor() = default;
    virtual bool Factor(const chrono::ChSparseMatrix& A, bool analyze) = 0;
    virtual bool Solve(const chrono::ChVectorDynamic<double>& b, chrono::ChVectorDynamic<double>& x) = 0;
};
// Apple Accelerate factorization of the kinds of MakeAccelerateSolver (null when not built on macOS)
std::unique_ptr<OmpSparseFactor> MakeAccelerateFactor(int kind);

// Initial peridynamic bonds (needs every item in the system; called before the first step).
void PeriSetup(OmpSys* s);
// solver set-up shared by every dynamics step (joint-limit solver wrapper, VI iteration count)
void PrepareStepSolver(OmpSys* s);

// Shared internal helpers across bridge translation units (declarations only; defined in the
// corresponding .cpp files to avoid ODR violations).
namespace omp {

inline chrono::ChVector3d V(const double* p) {
    return chrono::ChVector3d(p[0], p[1], p[2]);
}
inline OmpAdaptState* AdaptState(OmpSys* s) noexcept {
    return s ? s->adapt.get() : nullptr;
}

// Core geometry / material / body helpers (omp_chrono.cpp)
chrono::ChQuaterniond QuatZ(const chrono::ChVector3d& axis_in);
std::shared_ptr<chrono::ChContactMaterialSMC> SmcMat(double friction, double restitution, double young, double rolling,
                                                     double spinning);
std::shared_ptr<chrono::ChBody> AsBody(std::shared_ptr<chrono::ChBodyFrame> f, const char* what);
bool Immovable(const std::shared_ptr<chrono::ChBodyFrame>& a, const std::shared_ptr<chrono::ChBodyFrame>& b);

// Adaptive stepping & plasticity helpers (omp_chrono.cpp)
bool CheckPlasticity(OmpSys* s);
bool IsMultiIterImplicit(const std::shared_ptr<chrono::ChTimestepper>& ts);
void ApplyImplicitAdaptSettings(OmpSys* s, const OmpAdaptState& st);
double ComputeMaxPlasticStrain(OmpSys* s);

// Collision envelope & splitting helpers (omp_bodies.cpp)
double BoxExtentMin(const std::vector<chrono::ChVector3d>& v);
int SplitCount(double length, double thickness);
void ApplyCollisionModel(const OmpSys* s, chrono::ChCollisionModel* cm, double hmin);
void AutoCollisionSize(OmpSys* s, chrono::ChBody& b, double hmin);

// FEA & multiphysics helpers shared with monitors (omp_fea.cpp)
MpSolid& GetMp(OmpSys* s, int id);
bool MpElementLoads(MpSolid& ms, const std::shared_ptr<chrono::fea::ChFieldElement>& el, chrono::ChVectorDynamic<>& Fi);
void LinearEval(OmpSys* s, int n, double* out, const std::function<void(double*)>& eval);
void MpGeometricLoads(OmpSys* s,
                      MpSolid& ms,
                      const std::vector<std::shared_ptr<chrono::fea::ChFieldElement>>& els,
                      std::vector<chrono::ChVectorDynamic<>>& out);

// Leaves out the geometric (initial stress) stiffness of the multiphysics deformation / thermo-deformation parts
// while it lives, and restores their previous settings afterwards (also when an exception is thrown). Used by the
// linear static analysis (omp_static) and by the reference stiffness and pre-buckling solve of the linear buckling
// analysis: at a state x0 prestressed by an imposed temperature (thermal eigenstress of the constrained expansion),
// the complete tangent would add the stress stiffening of that eigenstress, so that a single linear solve is not the
// small-displacement solution (the deflection of a bimetal strip is too large, and at a large temperature change it
// can even reverse). At a stress-free x0 the geometric part is zero and this changes nothing. (omp_fea.cpp)
class MpMaterialStiffnessOnly {
  public:
    explicit MpMaterialStiffnessOnly(OmpSys* s);
    ~MpMaterialStiffnessOnly();
    MpMaterialStiffnessOnly(const MpMaterialStiffnessOnly&) = delete;
    MpMaterialStiffnessOnly& operator=(const MpMaterialStiffnessOnly&) = delete;

  private:
    std::vector<std::pair<std::shared_ptr<chrono::fea::ChFEModelDeformation>, bool>> deform;
    std::vector<std::pair<std::shared_ptr<chrono::fea::ChFEModelThermoDeformation>, bool>> thermo;
};

// Solver, joint-limit, spring-stiffening, modal-reduction & free-motion helpers (omp_solvers.cpp)
std::vector<int> RedundantConstraintRows(const chrono::ChSparseMatrix& A, int row0, int m, int col0, int nv);
chrono::ChSparseMatrix WithoutRowsCols(const chrono::ChSparseMatrix& A, const std::vector<int>& rows,
                                       const std::vector<int>& cols);
void WrapLimitSolver(OmpSys* s);
void SetViIterations(OmpSys* s);
void StiffenSprings(OmpSys* s);
void StiffenStiffSpringsForStep(OmpSys* s, double h);
void ReduceModal(OmpSys* s);
void FlushSolverNote(const OmpSys* s);
void CheckFreeMotion(OmpSys* s);
void CheckFreeMotionIfRefused(OmpSys* s);

}  // namespace omp

inline void omp_set_err(OmpSys* s, const char* msg) noexcept {
    if (!s)
        return;
    try {
        s->err = msg ? msg : "unknown Chrono error";
    } catch (...) {
    }
}

template <typename Ret, typename Fn>
Ret omp_guarded(OmpSys* s, Ret fallback, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::exception& e) {
        omp_set_err(s, e.what());
        return fallback;
    } catch (...) {
        omp_set_err(s, "unknown Chrono error");
        return fallback;
    }
}

template <typename Fn>
void omp_guarded(OmpSys* s, Fn&& fn) noexcept {
    try {
        fn();
    } catch (const std::exception& e) {
        omp_set_err(s, e.what());
    } catch (...) {
        omp_set_err(s, "unknown Chrono error");
    }
}

#define OMP_TRY try {
#define OMP_CATCH(ret)                          \
    }                                           \
    catch (const std::exception& e) {           \
        omp_set_err(s, e.what());               \
        return ret;                             \
    }                                           \
    catch (...) {                               \
        omp_set_err(s, "unknown Chrono error"); \
        return ret;                             \
    }

#endif
