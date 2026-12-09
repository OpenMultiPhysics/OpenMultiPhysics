// Internal state of the omp_chrono bridge, shared by omp_chrono.cpp and omp_vehicle.cpp.
#ifndef OMP_INTERNAL_H
#define OMP_INTERNAL_H

#include "omp_chrono.h"

#include <atomic>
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

namespace chrono {
namespace peridynamics {
class ChPeridynamics;
class ChMatterPeriBase;
}  // namespace peridynamics
}  // namespace chrono

namespace omp {

using namespace chrono;
using namespace chrono::fea;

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
};

struct MpSolid {
    int mode = 0;
    int etype = 0;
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

struct OmpFreqJob;  // linearized matrices of a frequency response in progress (omp_freq_prepare)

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
    // Chrono::Multicore NSC: the time at which the per-body contact forces (Fc) were computed last
    double nsc_forces_time = -1e300;
    std::string err;
    std::vector<std::shared_ptr<chrono::ChFunction>> funcs;
    std::vector<std::shared_ptr<chrono::ChBody>> bodies;
    std::shared_ptr<chrono::ChBody> ground;
    std::vector<std::shared_ptr<chrono::ChShaft>> shafts;
    std::vector<omp::Item> items;
    std::vector<std::shared_ptr<chrono::fea::ChMesh>> meshes;
    std::vector<int> mesh_modal;  // index into modal or -1
    std::vector<omp::ModalMesh> modal;
    std::vector<std::shared_ptr<chrono::fea::ChNodeFEAbase>> nodes;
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
    // which factorization the default direct solver used and why (omp_solver_note)
    std::string solver_note;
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

#define OMP_TRY try {
#define OMP_CATCH(ret)                    \
    }                                     \
    catch (const std::exception& e) {     \
        s->err = e.what();                \
        return ret;                       \
    }                                     \
    catch (...) {                         \
        s->err = "unknown Chrono error"; \
        return ret;                       \
    }

#endif
