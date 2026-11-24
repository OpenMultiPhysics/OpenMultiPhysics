// =============================================================================
// omp_chrono — Chrono::Vehicle part of the bridge: predefined wheeled and tracked
// vehicles (chrono_models), vehicles from JSON specification files, rigid and SCM
// terrains, and open-loop / path-follower / data-file drivers. All objects live in the
// OmpSys ChSystem, so vehicles interact with every other component of the model.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/ChDriver.h"
#include "chrono_vehicle/ChPowertrainAssembly.h"
#include "chrono_vehicle/driver/ChPathFollowerDriver.h"
#include "chrono_vehicle/driver/ChDataDriver.h"
#include "chrono_vehicle/terrain/RigidTerrain.h"
#include "chrono_vehicle/terrain/FlatTerrain.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"
#include "chrono_vehicle/utils/ChVehicleUtilsJSON.h"
#include "chrono_vehicle/utils/ChVehiclePath.h"
#include "chrono_vehicle/wheeled_vehicle/ChWheeledVehicle.h"
#include "chrono_vehicle/wheeled_vehicle/vehicle/WheeledVehicle.h"
#include "chrono_vehicle/tracked_vehicle/ChTrackedVehicle.h"

#include "chrono_models/vehicle/hmmwv/HMMWV.h"
#include "chrono_models/vehicle/sedan/Sedan.h"
#include "chrono_models/vehicle/uaz/UAZBUS.h"
#include "chrono_models/vehicle/gator/Gator.h"
#include "chrono_models/vehicle/citybus/CityBus.h"
#include "chrono_models/vehicle/man/MAN_5t.h"
#include "chrono_models/vehicle/man/MAN_7t.h"
#include "chrono_models/vehicle/man/MAN_10t.h"
#include "chrono_models/vehicle/feda/FEDA.h"
#include "chrono_models/vehicle/jeep/Cherokee.h"
#include "chrono_models/vehicle/bmw/BMW_E90.h"
#include "chrono_models/vehicle/artcar/ARTcar.h"
#include "chrono_models/vehicle/duro/Duro.h"
#include "chrono_models/vehicle/gclass/G500.h"
#include "chrono_models/vehicle/unimog/U401.h"
#include "chrono_models/vehicle/mtv/MTV.h"
#include "chrono_models/vehicle/mtv/LMTV.h"
#include "chrono_models/vehicle/mrole/mrole.h"
#include "chrono_models/vehicle/m113/M113.h"
#include "chrono_models/vehicle/marder/Marder.h"

using namespace chrono;
using namespace chrono::vehicle;

namespace omp {

// --------------------------------------------------------------- detection helpers (C++17)
#define OMP_HAS(name, expr)                                                       \
    template <class T, class = void>                                              \
    struct name : std::false_type {};                                             \
    template <class T>                                                            \
    struct name<T, std::void_t<decltype(expr)>> : std::true_type {};
OMP_HAS(HasTire, std::declval<T&>().SetTireType(TireModelType::TMEASY))
OMP_HAS(HasEngine, std::declval<T&>().SetEngineType(EngineModelType::SHAFTS))
OMP_HAS(HasTrans, std::declval<T&>().SetTransmissionType(TransmissionModelType::AUTOMATIC_SHAFTS))
OMP_HAS(HasDrive, std::declval<T&>().SetDriveType(DrivelineTypeWV::AWD))
OMP_HAS(HasDriveline, std::declval<T&>().SetDrivelineType(DrivelineTypeWV::AWD))
OMP_HAS(HasDrivelineTV, std::declval<T&>().SetDrivelineType(DrivelineTypeTV::BDS))
OMP_HAS(HasBrake, std::declval<T&>().SetBrakeType(BrakeType::SHAFTS))
OMP_HAS(HasSteering, std::declval<T&>().SetSteeringType(SteeringTypeWV::PITMAN_ARM))
OMP_HAS(HasShoe, std::declval<T&>().SetTrackShoeType(TrackShoeType::SINGLE_PIN))

static const TireModelType kTires[] = {TireModelType::TMEASY, TireModelType::PAC89,  TireModelType::PAC02,
                                       TireModelType::FIALA,  TireModelType::TMSIMPLE, TireModelType::RIGID,
                                       TireModelType::RIGID_MESH, TireModelType::ANCF, TireModelType::REISSNER,
                                       TireModelType::FEA};
static const EngineModelType kEngines[] = {EngineModelType::SHAFTS, EngineModelType::SIMPLE_MAP, EngineModelType::SIMPLE};
static const TransmissionModelType kTrans[] = {TransmissionModelType::AUTOMATIC_SHAFTS, TransmissionModelType::AUTOMATIC_SIMPLE_MAP,
                                               TransmissionModelType::AUTOMATIC_SIMPLE_CVT, TransmissionModelType::MANUAL_SHAFTS};
static const DrivelineTypeWV kDrives[] = {DrivelineTypeWV::AWD, DrivelineTypeWV::RWD, DrivelineTypeWV::FWD, DrivelineTypeWV::SIMPLE,
                                          DrivelineTypeWV::AWD6, DrivelineTypeWV::AWD8, DrivelineTypeWV::SIMPLE_XWD};
static const BrakeType kBrakes[] = {BrakeType::SHAFTS, BrakeType::SIMPLE};
static const SteeringTypeWV kSteer[] = {SteeringTypeWV::PITMAN_ARM, SteeringTypeWV::PITMAN_ARM_SHAFTS, SteeringTypeWV::RACK_PINION};

template <class E, size_t N>
E pick(const E (&arr)[N], double v) {
    int i = (int)v;
    return arr[(i >= 0 && i < (int)N) ? i : 0];
}

// --------------------------------------------------------------- vehicle wrapper

struct VisPart {
    int body;
    int shape;  // 0 box, 2 cylinder (axis Y)
    ChVector3d size;
    ChVector3d offset;
};

struct VehicleBase {
    virtual ~VehicleBase() {}
    virtual ChVehicle& Veh() = 0;
    virtual void ModelSync(double t, const DriverInputs& in, const ChTerrain& terrain) = 0;
    virtual void ModelAdvance(double h) = 0;
    ChWheeledVehicle* Wheeled() { return dynamic_cast<ChWheeledVehicle*>(&Veh()); }
    ChTrackedVehicle* Tracked() { return dynamic_cast<ChTrackedVehicle*>(&Veh()); }

    std::shared_ptr<ChTerrain> terrain;
    std::shared_ptr<ChDriver> driver;
    std::shared_ptr<ChFunction> f_throttle, f_steer, f_brake;
    DriverInputs inputs;
    int chassis = -1;
    std::vector<VisPart> parts;
    std::vector<std::shared_ptr<ChTire>> tires;
    // Height of every spindle in the chassis frame at the first output (reference of the wheel travel).
    std::vector<double> spindle_z0;

    void Sync(double t) {
        if (driver) {
            driver->Synchronize(t);
            inputs = driver->GetInputs();
        } else {
            inputs.m_throttle = f_throttle ? ChClamp(f_throttle->GetVal(t), 0.0, 1.0) : 0.0;
            inputs.m_steering = f_steer ? ChClamp(f_steer->GetVal(t), -1.0, 1.0) : 0.0;
            inputs.m_braking = f_brake ? ChClamp(f_brake->GetVal(t), 0.0, 1.0) : 0.0;
        }
        if (terrain)
            terrain->Synchronize(t);
        static FlatTerrain none(0.0);
        ModelSync(t, inputs, terrain ? *terrain : (const ChTerrain&)none);
    }
    void Advance(double h) {
        if (driver)
            driver->Advance(h);
        if (terrain)
            terrain->Advance(h);
        ModelAdvance(h);
    }
};

template <class M>
struct WheeledModel : VehicleBase {
    std::unique_ptr<M> m;
    ChVehicle& Veh() override { return m->GetVehicle(); }
    void ModelSync(double t, const DriverInputs& in, const ChTerrain& terrain) override { m->Synchronize(t, in, terrain); }
    void ModelAdvance(double h) override { m->Advance(h); }
};

template <class M>
struct TrackedModel : VehicleBase {
    std::unique_ptr<M> m;
    ChVehicle& Veh() override { return m->GetVehicle(); }
    void ModelSync(double t, const DriverInputs& in, const ChTerrain&) override { m->Synchronize(t, in); }
    void ModelAdvance(double h) override { m->Advance(h); }
};

struct JsonVehicle : VehicleBase {
    std::unique_ptr<WheeledVehicle> v;
    ChVehicle& Veh() override { return *v; }
    void ModelSync(double t, const DriverInputs& in, const ChTerrain& terrain) override { v->Synchronize(t, in, terrain); }
    void ModelAdvance(double h) override { v->Advance(h); }
};

static ChCoordsys<> InitCsys(const double init[5]) {
    return ChCoordsys<>(ChVector3d(init[0], init[1], init[2]), QuatFromAngleZ(init[3] * CH_DEG_TO_RAD));
}

template <class M>
static std::shared_ptr<VehicleBase> MakeWheeled(ChSystem* sys, const double* o, int no, const double init[5]) {
    auto O = [&](int i, double d = 0) { return i < no ? o[i] : d; };
    auto w = std::make_shared<WheeledModel<M>>();
    w->m = std::make_unique<M>(sys);
    M& m = *w->m;
    m.SetContactMethod(dynamic_cast<ChSystemNSC*>(sys) ? ChContactMethod::NSC : ChContactMethod::SMC);
    m.SetChassisFixed(O(6) > 0.5);
    m.SetInitPosition(InitCsys(init));
    m.SetInitFwdVel(init[4]);
    if constexpr (HasTire<M>::value)
        m.SetTireType(pick(kTires, O(0)));
    if constexpr (HasEngine<M>::value)
        m.SetEngineType(pick(kEngines, O(1)));
    if constexpr (HasTrans<M>::value)
        m.SetTransmissionType(pick(kTrans, O(2)));
    if constexpr (HasDrive<M>::value)
        m.SetDriveType(pick(kDrives, O(3)));
    else if constexpr (HasDriveline<M>::value)
        m.SetDrivelineType(pick(kDrives, O(3)));
    if constexpr (HasBrake<M>::value)
        m.SetBrakeType(pick(kBrakes, O(4)));
    if constexpr (HasSteering<M>::value)
        m.SetSteeringType(pick(kSteer, O(5)));
    m.Initialize();
    m.SetChassisVisualizationType(VisualizationType::NONE);
    return w;
}

template <class M>
static std::shared_ptr<VehicleBase> MakeTracked(ChSystem* sys, const double* o, int no, const double init[5]) {
    auto O = [&](int i, double d = 0) { return i < no ? o[i] : d; };
    auto w = std::make_shared<TrackedModel<M>>();
    w->m = std::make_unique<M>(sys);
    M& m = *w->m;
    m.SetContactMethod(dynamic_cast<ChSystemNSC*>(sys) ? ChContactMethod::NSC : ChContactMethod::SMC);
    m.SetChassisFixed(O(6) > 0.5);
    m.SetInitPosition(InitCsys(init));
    m.SetInitFwdVel(init[4]);
    if constexpr (HasShoe<M>::value)
        m.SetTrackShoeType(O(0) > 0.5 ? TrackShoeType::DOUBLE_PIN : TrackShoeType::SINGLE_PIN);
    if constexpr (HasEngine<M>::value)
        m.SetEngineType(pick(kEngines, O(1)));
    if constexpr (HasTrans<M>::value)
        m.SetTransmissionType(pick(kTrans, O(2)));
    if constexpr (HasDrivelineTV<M>::value)
        m.SetDrivelineType(O(3) > 0.5 ? DrivelineTypeTV::SIMPLE : DrivelineTypeTV::BDS);
    if constexpr (HasBrake<M>::value)
        m.SetBrakeType(pick(kBrakes, O(4)));
    m.Initialize();
    return w;
}

// Chrono's own visualization of the vehicle (meshes of the predefined models, primitives for
// linkages), exported to the GUI through omp_body_visual.
static void SetVisualization(VehicleBase& vb) {
    auto& veh = vb.Veh();
    try {
        veh.SetChassisVisualizationType(VisualizationType::MESH);
        if (auto wv = vb.Wheeled()) {
            wv->SetSuspensionVisualizationType(VisualizationType::PRIMITIVES);
            wv->SetSteeringVisualizationType(VisualizationType::PRIMITIVES);
            wv->SetWheelVisualizationType(VisualizationType::MESH);
            wv->SetTireVisualizationType(VisualizationType::MESH);
        } else if (auto tv = vb.Tracked()) {
            tv->SetSprocketVisualizationType(VisualizationType::MESH);
            tv->SetIdlerVisualizationType(VisualizationType::MESH);
            tv->SetIdlerWheelVisualizationType(VisualizationType::MESH);
            tv->SetSuspensionVisualizationType(VisualizationType::PRIMITIVES);
            tv->SetRoadWheelVisualizationType(VisualizationType::MESH);
            tv->SetTrackShoeVisualizationType(VisualizationType::MESH);
        }
    } catch (...) {
        // a missing mesh file leaves the primitive visualization
    }
}

static void RegisterParts(OmpSys* s, VehicleBase& vb) {
    SetVisualization(vb);
    auto& veh = vb.Veh();
    auto ch = veh.GetChassisBody();
    s->bodies.push_back(ch);
    vb.chassis = (int)s->bodies.size() - 1;
    ChVector3d lo(1e30), hi(-1e30);
    auto extend = [&](const ChVector3d& p) {
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    };
    if (auto wv = vb.Wheeled()) {
        for (auto& axle : wv->GetAxles()) {
            for (auto& wheel : axle->GetWheels()) {
                auto sp = wheel->GetSpindle();
                s->bodies.push_back(sp);
                double r = 0.4, wdt = 0.25;
                if (auto t = wheel->GetTire()) {
                    r = t->GetRadius();
                    wdt = t->GetWidth();
                    vb.tires.push_back(t);
                } else {
                    vb.tires.push_back(nullptr);
                }
                vb.parts.push_back({(int)s->bodies.size() - 1, 2, ChVector3d(r, wdt, 0), VNULL});
                extend(ch->GetFrameRefToAbs().TransformPointParentToLocal(sp->GetPos()));
            }
        }
    } else if (auto tv = vb.Tracked()) {
        for (int side = 0; side < 2; side++) {
            auto ta = tv->GetTrackAssembly(side == 0 ? VehicleSide::LEFT : VehicleSide::RIGHT);
            for (size_t i = 0; i < ta->GetNumTrackSuspensions(); i++) {
                auto b = ta->GetRoadWheel(i)->GetBody();
                s->bodies.push_back(b);
                vb.parts.push_back({(int)s->bodies.size() - 1, 2, ChVector3d(0.3, 0.2, 0), VNULL});
                extend(ch->GetFrameRefToAbs().TransformPointParentToLocal(b->GetPos()));
            }
            for (size_t i = 0; i < ta->GetNumTrackShoes(); i++) {
                auto b = ta->GetTrackShoe(i)->GetShoeBody();
                s->bodies.push_back(b);
                vb.parts.push_back({(int)s->bodies.size() - 1, 0, ChVector3d(0.12, 0.4, 0.04), VNULL});
            }
        }
    }
    if (lo.x() > hi.x()) {
        lo = ChVector3d(-2, -1, -0.5);
        hi = ChVector3d(2, 1, 0);
    }
    ChVector3d size(hi.x() - lo.x() + 0.8, std::max(hi.y() - lo.y() - 0.2, 0.6), 0.9);
    ChVector3d c = (lo + hi) * 0.5;
    c.z() = hi.z() + 0.35;
    vb.parts.insert(vb.parts.begin(), {vb.chassis, 0, size, c});
    // every other moving body of the vehicle (suspension arms, steering links, sprockets,
    // idlers, …) is drawn from its Chrono visualization assets (shape -1: no primitive)
    std::set<ChBody*> known;
    for (auto& b : s->bodies)
        if (b)
            known.insert(b.get());
    for (auto& b : s->sys.GetBodies()) {
        if (known.count(b.get()) || b->IsFixed() || !b->GetVisualModel())
            continue;
        s->bodies.push_back(b);
        vb.parts.push_back({(int)s->bodies.size() - 1, -1, VNULL, VNULL});
    }
}

// --------------------------------------------------------------- output helpers

// Wheels of a wheeled vehicle in output order (axle by axle, wheels of an axle in Chrono order),
// at most 8, with their axle index.
std::vector<std::pair<int, std::shared_ptr<ChWheel>>> OutputWheels(ChWheeledVehicle& wv) {
    std::vector<std::pair<int, std::shared_ptr<ChWheel>>> w;
    const auto& axles = wv.GetAxles();
    for (int a = 0; a < (int)axles.size(); a++)
        for (auto& wheel : axles[a]->GetWheels())
            if (w.size() < 8)
                w.push_back({a, wheel});
    return w;
}

// Spring and shock of a suspension side: the force elements named like them, else the first two.
void SuspensionForces(ChSuspension& susp, VehicleSide side, double& spring, double& shock) {
    spring = shock = 0;
    auto f = susp.ReportSuspensionForce(side);
    if (f.empty())
        return;
    auto has = [](const std::string& n, const char* a, const char* b) {
        std::string l = n;
        for (auto& c : l)
            c = (char)std::tolower((unsigned char)c);
        return l.find(a) != std::string::npos || l.find(b) != std::string::npos;
    };
    int is = -1, ik = -1;
    for (int i = 0; i < (int)f.size(); i++) {
        if (is < 0 && has(f[i].name, "spring", "leaf"))
            is = i;
        else if (ik < 0 && has(f[i].name, "shock", "damper"))
            ik = i;
    }
    if (is < 0)
        is = (ik == 0 && f.size() > 1) ? 1 : 0;
    if (ik < 0 && f.size() > 1)
        ik = (is == 0) ? 1 : 0;
    if (ik == is)
        ik = -1;
    spring = f[is].force;
    if (ik >= 0)
        shock = f[ik].force;
}

}  // namespace omp

using namespace omp;

void OmpSys::VehicleSync(double t) {
    for (auto& v : vehicles)
        v->Sync(t);
}

void OmpSys::VehicleAdvance(double h) {
    for (auto& v : vehicles)
        v->Advance(h);
}

static VehicleBase& GetVeh(OmpSys* s, int v) {
    if (v < 0 || v >= (int)s->vehicles.size())
        throw std::runtime_error("invalid vehicle id");
    return *s->vehicles[v];
}

extern "C" {

int omp_vehicle_add(OmpSys* s, int model, const char* json, const char* engine_json, const char* trans_json,
                    const char* tire_json, const double* o, int no, const double init[5]) {
    OMP_TRY
    ChSystem* sys = &s->sys;
    std::shared_ptr<VehicleBase> v;
    using namespace chrono::vehicle;
    switch (model) {
        case 0: v = MakeWheeled<hmmwv::HMMWV_Full>(sys, o, no, init); break;
        case 1: v = MakeWheeled<hmmwv::HMMWV_Reduced>(sys, o, no, init); break;
        case 2: v = MakeWheeled<sedan::Sedan>(sys, o, no, init); break;
        case 3: v = MakeWheeled<uaz::UAZBUS>(sys, o, no, init); break;
        case 4: v = MakeWheeled<gator::Gator>(sys, o, no, init); break;
        case 5: v = MakeWheeled<citybus::CityBus>(sys, o, no, init); break;
        case 6: v = MakeWheeled<man::MAN_5t>(sys, o, no, init); break;
        case 7: v = MakeWheeled<man::MAN_7t>(sys, o, no, init); break;
        case 8: v = MakeWheeled<man::MAN_10t>(sys, o, no, init); break;
        case 9: v = MakeWheeled<feda::FEDA>(sys, o, no, init); break;
        case 10: v = MakeWheeled<jeep::Cherokee>(sys, o, no, init); break;
        case 11: v = MakeWheeled<bmw::BMW_E90>(sys, o, no, init); break;
        case 12: v = MakeWheeled<artcar::ARTcar>(sys, o, no, init); break;
        case 13: v = MakeWheeled<duro::Duro>(sys, o, no, init); break;
        case 14: v = MakeWheeled<gclass::G500>(sys, o, no, init); break;
        case 15: v = MakeWheeled<unimog::U401>(sys, o, no, init); break;
        case 16: v = MakeWheeled<fmtv::MTV>(sys, o, no, init); break;
        case 17: v = MakeWheeled<fmtv::LMTV>(sys, o, no, init); break;
        case 18: v = MakeWheeled<mrole::mrole_Full>(sys, o, no, init); break;
        case -1: {
            auto jv = std::make_shared<JsonVehicle>();
            jv->v = std::make_unique<WheeledVehicle>(sys, std::string(json ? json : ""));
            bool fixed = no > 6 && o[6] > 0.5;
            jv->v->Initialize(InitCsys(init), init[4]);
            if (fixed)
                jv->v->GetChassisBody()->SetFixed(true);
            if (engine_json && *engine_json && trans_json && *trans_json) {
                auto engine = ReadEngineJSON(engine_json);
                auto trans = ReadTransmissionJSON(trans_json);
                auto pt = chrono_types::make_shared<ChPowertrainAssembly>(engine, trans);
                jv->v->InitializePowertrain(pt);
            }
            if (tire_json && *tire_json) {
                for (auto& axle : jv->v->GetAxles())
                    for (auto& wheel : axle->GetWheels()) {
                        auto tire = ReadTireJSON(tire_json);
                        jv->v->InitializeTire(tire, wheel, VisualizationType::NONE);
                    }
            }
            v = jv;
            break;
        }
        default:
            throw std::runtime_error("unknown vehicle model");
    }
    RegisterParts(s, *v);
    s->vehicles.push_back(v);
    return (int)s->vehicles.size() - 1;
    OMP_CATCH(-1)
}

int omp_tracked_vehicle_add(OmpSys* s, int model, const double* o, int no, const double init[5]) {
    OMP_TRY
    std::shared_ptr<VehicleBase> v;
    if (model == 1)
        v = MakeTracked<marder::Marder>(&s->sys, o, no, init);
    else
        v = MakeTracked<m113::M113>(&s->sys, o, no, init);
    RegisterParts(s, *v);
    s->vehicles.push_back(v);
    return (int)s->vehicles.size() - 1;
    OMP_CATCH(-1)
}

int omp_terrain_add(OmpSys* s, int vehicle, int type, const char* file, const double* p, int np) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto& vb = GetVeh(s, vehicle);
    auto mat = s->Mat(P(3, 0.9), P(4, 0.01), P(5, 2e7));
    if (type <= 3) {
        auto t = chrono_types::make_shared<RigidTerrain>(&s->sys);
        ChCoordsys<> c(ChVector3d(0, 0, P(2, 0)), QUNIT);
        switch (type) {
            case 2:
                t->AddPatch(mat, c, std::string(file ? file : ""), true, 0.01, false);
                break;
            case 3:
                t->AddPatch(mat, c, std::string(file ? file : ""), P(0, 100), P(1, 100), 0, P(6, 1), false);
                break;
            default:
                t->AddPatch(mat, c, P(0, 200), P(1, 200), 1, false, 1, false);
                break;
        }
        t->Initialize();
        vb.terrain = t;
    } else {
        auto t = chrono_types::make_shared<SCMTerrain>(&s->sys, false);
        t->SetReferenceFrame(ChCoordsys<>(ChVector3d(0, 0, P(2, 0)), QUNIT));
        t->SetSoilParameters(P(6, 0.2e6), P(7, 0), P(8, 1.1), P(9, 0), P(10, 30), P(11, 0.01), P(12, 4e7), P(13, 3e4));
        t->Initialize(P(0, 40), P(1, 10), P(14, 0.05));
        // ray-cast only around the vehicle (as in the Chrono SCM demos)
        t->AddActiveDomain(vb.Veh().GetChassisBody(), VNULL, ChVector3d(8, 4, 2));
        vb.terrain = t;
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_driver_add(OmpSys* s, int vehicle, int type, int fn1, int fn2, int fn3, const double* p, int np, const char* file) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < np ? p[i] : d; };
    auto& vb = GetVeh(s, vehicle);
    auto& veh = vb.Veh();
    switch (type) {
        case 0:
            vb.f_throttle = s->Fn(fn1, 0.0);
            vb.f_steer = s->Fn(fn2, 0.0);
            vb.f_brake = s->Fn(fn3, 0.0);
            vb.driver = nullptr;
            break;
        case 1: {
            ChVector3d start = veh.GetPos();
            start.z() = 0.5;
            double yaw = veh.GetRot().GetCardanAnglesZYX().z();
            ChVector3d fwd(std::cos(yaw), std::sin(yaw), 0);
            std::shared_ptr<ChBezierCurve> path;
            int shape = (int)P(0);
            if (shape == 1)
                path = CirclePath(start, P(2, 20), P(1, 20), P(3) >= 0, 2);
            else if (shape == 2)
                path = DoubleLaneChangePath(start, 13.5, P(3, 4.0), 11.0, P(1, 50), true);
            else
                path = StraightLinePath(start, start + fwd * P(1, 200), 1);
            double speed = s->Fn(fn1, 10.0)->GetVal(0);
            auto d = chrono_types::make_shared<ChPathFollowerDriver>(veh, path, "path", speed);
            d->GetSteeringController().SetLookAheadDistance(5);
            d->GetSteeringController().SetGains(0.8, 0, 0);
            d->GetSpeedController().SetGains(0.4, 0, 0);
            auto fs = s->Fn(fn1, 10.0);
            s->prestep.push_back([d, fs](double t) { d->SetDesiredSpeed(fs->GetVal(t)); });
            d->Initialize();
            vb.driver = d;
            break;
        }
        case 2: {
            auto d = chrono_types::make_shared<ChDataDriver>(veh, std::string(file ? file : ""));
            d->Initialize();
            vb.driver = d;
            break;
        }
        default:
            throw std::runtime_error("unknown driver type");
    }
    return 0;
    OMP_CATCH(-1)
}

int omp_vehicle_chassis(OmpSys* s, int vehicle) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return -1;
    return s->vehicles[vehicle]->chassis;
}

int omp_vehicle_wheels(OmpSys* s, int vehicle) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return 0;
    return (int)s->vehicles[vehicle]->tires.size();
}

int omp_vehicle_get(OmpSys* s, int vehicle, double* out, int max) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return 0;
    auto& vb = *s->vehicles[vehicle];
    std::vector<double> v;
    try {
        auto& veh = vb.Veh();
        auto p = veh.GetPos();
        auto vel = veh.GetChassisBody()->GetPosDt();
        auto e = veh.GetRot().GetCardanAnglesZYX();
        double es = 0, et = 0, gear = 0, dt = 0, tq = 0;
        if (auto en = veh.GetEngine()) {
            es = en->GetMotorSpeed();
            et = en->GetOutputMotorshaftTorque();
        }
        if (auto tr = veh.GetTransmission()) {
            gear = tr->GetCurrentGear();
            tq = tr->GetOutputDriveshaftTorque();
        }
        double spr[2] = {0, 0}, sprq[2] = {0, 0};
        if (auto wv = vb.Wheeled()) {
            if (auto dl = wv->GetDriveline())
                dt = dl->GetOutputDriveshaftSpeed();
        } else if (auto tv = vb.Tracked()) {
            if (auto dl = tv->GetDriveline()) {
                dt = dl->GetOutputDriveshaftSpeed();
                for (int k = 0; k < 2; k++) {
                    spr[k] = dl->GetSprocketSpeed(k == 0 ? LEFT : RIGHT);
                    sprq[k] = dl->GetSprocketTorque(k == 0 ? LEFT : RIGHT);
                }
            }
        }
        v = {p.x(), p.y(), p.z(), vel.x(), vel.y(), vel.z(), veh.GetSpeed(), e.z(), e.x(), e.y(), es, et, gear,
             vb.inputs.m_throttle, vb.inputs.m_steering, vb.inputs.m_braking, dt, tq, spr[0], spr[1], sprq[0], sprq[1]};
        if (auto wv = vb.Wheeled()) {
            const auto& ref = veh.GetChassisBody()->GetFrameRefToAbs();
            auto dl = wv->GetDriveline();
            auto wheels = OutputWheels(*wv);
            bool first = vb.spindle_z0.empty();
            for (size_t k = 0; k < wheels.size(); k++) {
                int a = wheels[k].first;
                auto& wheel = wheels[k].second;
                auto axle = wv->GetAxle(a);
                VehicleSide side = wheel->GetSide();
                auto spindle = wheel->GetSpindle();
                double om = spindle->GetAngVelLocal().y();
                double fx = 0, fy = 0, fz = 0, mx = 0, my = 0, mz = 0, sl = 0, sa = 0;
                if (auto t = wheel->GetTire()) {
                    // force in the tire frame at the contact patch (zero when not in contact);
                    // guarded in case a tire model cannot report it
                    try {
                        ChCoordsys<> cs;
                        auto tf = t->ReportTireForceLocal(vb.terrain.get(), cs);
                        fx = tf.force.x();
                        fy = tf.force.y();
                        fz = tf.force.z();
                        mx = tf.moment.x();
                        my = tf.moment.y();
                        mz = tf.moment.z();
                    } catch (...) {
                    }
                    sl = t->GetLongitudinalSlip();
                    sa = t->GetSlipAngle();
                }
                // steer angle: heading of the spin axis (spindle Y) in the chassis frame
                auto axis = ref.TransformDirectionParentToLocal(spindle->GetRotMat().GetAxisY());
                double steer = std::atan2(-axis.x(), axis.y());
                // wheel travel: spindle height in the chassis frame relative to the first output (up = jounce)
                double z = ref.TransformPointParentToLocal(spindle->GetPos()).z();
                if (first)
                    vb.spindle_z0.push_back(z);
                double travel = k < vb.spindle_z0.size() ? z - vb.spindle_z0[k] : 0;
                double fs = 0, fd = 0, tb = 0, td = 0;
                if (axle->m_suspension)
                    SuspensionForces(*axle->m_suspension, side, fs, fd);
                if (auto br = axle->GetBrake(side))
                    tb = br->GetBrakeTorque();
                if (dl)
                    td = dl->GetSpindleTorque(a, side);
                v.insert(v.end(), {om, fx, fy, fz, sl, sa, mx, my, mz, steer, travel, fs, fd, tb, td});
            }
        }
    } catch (...) {
    }
    int n = std::min((int)v.size(), max);
    for (int i = 0; i < n; i++)
        out[i] = v[i];
    return n;
}

int omp_vehicle_wheel_info(OmpSys* s, int vehicle, double* out, int max_wheels) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return 0;
    auto& vb = *s->vehicles[vehicle];
    auto wv = vb.Wheeled();
    if (!wv)
        return 0;
    try {
        const auto& ref = wv->GetChassisBody()->GetFrameRefToAbs();
        auto wheels = OutputWheels(*wv);
        int n = std::min((int)wheels.size(), max_wheels);
        for (int k = 0; k < n; k++) {
            int a = wheels[k].first;
            auto& wheel = wheels[k].second;
            const auto& all = wv->GetAxle(a)->GetWheels();
            int pos = 0;
            if (all.size() > 2)
                pos = (std::find(all.begin(), all.end(), wheel) - all.begin()) < 2 ? 1 : 2;
            auto loc = ref.TransformPointParentToLocal(wheel->GetSpindle()->GetPos());
            double r = wheel->GetRadius(), w = wheel->GetWidth();
            if (auto t = wheel->GetTire()) {
                r = t->GetRadius();
                w = t->GetWidth();
            }
            double* o = out + 8 * k;
            o[0] = a;
            o[1] = wheel->GetSide() == LEFT ? 0 : 1;
            o[2] = pos;
            o[3] = loc.x();
            o[4] = loc.y();
            o[5] = loc.z();
            o[6] = r;
            o[7] = w;
        }
        return n;
    } catch (...) {
        return 0;
    }
}

int omp_vehicle_parts(OmpSys* s, int vehicle, double* out, int max_parts) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return 0;
    auto& vb = *s->vehicles[vehicle];
    int n = std::min((int)vb.parts.size(), max_parts);
    for (int i = 0; i < n; i++) {
        auto& p = vb.parts[i];
        double* o = out + 8 * i;
        o[0] = p.body;
        o[1] = p.shape;
        o[2] = p.size.x();
        o[3] = p.size.y();
        o[4] = p.size.z();
        o[5] = p.offset.x();
        o[6] = p.offset.y();
        o[7] = p.offset.z();
    }
    return n;
}

}  // extern "C"


int omp_terrain_heights(OmpSys* s, int vehicle, double x0, double y0, double dx, double dy, int nx, int ny, double* out) {
    OMP_TRY
    auto& vb = GetVeh(s, vehicle);
    if (!vb.terrain)
        return 0;
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++)
            out[j * nx + i] = vb.terrain->GetHeight(ChVector3d(x0 + i * dx, y0 + j * dy, 1000.0));
    return nx * ny;
    OMP_CATCH(-1)
}
