// Internal state of the omp_chrono bridge, shared by omp_chrono.cpp and omp_vehicle.cpp.
#ifndef OMP_INTERNAL_H
#define OMP_INTERNAL_H

#include "omp_chrono.h"

#include <atomic>
#include <functional>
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
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAbase.h"
#include "chrono/fea/ChElementBase.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChFEModel.h"
#include "chrono/fea/multiphysics/ChFieldElement.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono_modal/ChModalAssembly.h"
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
    std::vector<std::shared_ptr<ChElementBase>> elems;
};

struct ModalMesh {
    std::shared_ptr<chrono::modal::ChModalAssembly> assembly;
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
    std::vector<std::vector<int>> loc;  // per element: local indices of the monitored nodes
};

struct VehicleBase;  // defined in omp_vehicle.cpp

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

struct OmpSys {
    // the Chrono system (smooth SMC or non-smooth NSC contact, chosen at creation)
    std::unique_ptr<chrono::ChSystem> owned;
    chrono::ChSystem& sys;
    bool nsc = false;
    // Chrono::Multicore system (ChSystemMulticoreSMC / NSC): parallel collision detection and
    // iterative solver for rigid-body / contact dominated models
    bool multicore = false;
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
    // solver kind (omp_set_solver): iterative rigid-system VI solvers need explicit spring forces
    int solver_kind = 0;
    std::vector<std::shared_ptr<omp::VehicleBase>> vehicles;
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
    chrono::ChState x0;
    bool have_x0 = false;
    // cancel flag of the run (omp_set_cancel; the caller's AtomicBool), polled by long solves
    const std::atomic<unsigned char>* cancel = nullptr;
    bool Cancelled() const { return cancel && cancel->load(std::memory_order_relaxed) != 0; }

    OmpSys(bool nsc, bool multicore);
    // contact material of the system's contact method (friction, restitution, SMC Young's modulus)
    std::shared_ptr<chrono::ChContactMaterial> Mat(double friction, double restitution, double young);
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

// sparse direct solver on Apple Accelerate (null when not built on macOS)
namespace chrono {
class ChDirectSolverLS;
}
std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver();

// Initial peridynamic bonds (needs every item in the system; called before the first step).
void PeriSetup(OmpSys* s);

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
