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
#include <functional>
#include <cstring>
#include <type_traits>

#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsGearbox.h"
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
#include "chrono_vehicle/wheeled_vehicle/driveline/ChShaftsDriveline6WD.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChDeformableTire.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChRigidTire.h"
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
                                       TireModelType::RIGID_MESH, TireModelType::ANCF, TireModelType::REISSNER};
static const EngineModelType kEngines[] = {EngineModelType::SHAFTS, EngineModelType::SIMPLE_MAP, EngineModelType::SIMPLE};
static const TransmissionModelType kTrans[] = {TransmissionModelType::AUTOMATIC_SHAFTS, TransmissionModelType::AUTOMATIC_SIMPLE_MAP,
                                               TransmissionModelType::AUTOMATIC_SIMPLE_CVT};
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
    bool live_override = false;
    DriverInputs live_inputs;
    // Set once the interactive session sends inputs (omp_vehicle_set_inputs): from then on the steering input is
    // rate limited in simulation time, both in manual drive and when control returns to the model's driver.
    bool live_session = false;
    // steering input applied at the previous Sync, and its time
    double steer_prev = 0, t_prev = 0;
    bool has_prev = false;
    // Largest rate of the normalized steering input in a live session [1/s]: lock to lock (-1 to +1) in 0.5 s.
    // The steering mechanisms turn their arm kinematically to the input angle, so an input that jumps (a slider
    // dragged across, a switch between manual and model driver) turns the linkage through up to 2 x max angle in
    // one step, more than the linearized step can keep assembled: the front wheels flip about their kingpins
    // (HMMWV on SCM soil, 2 ms step: jumps of 1.5 fail, ramps up to 30/s stay assembled).
    static constexpr double kLiveSteerRate = 4.0;
    int chassis = -1;
    std::vector<VisPart> parts;
    std::vector<std::shared_ptr<ChTire>> tires;
    // Height of every spindle in the chassis frame at the first output (reference of the wheel travel).
    std::vector<double> spindle_z0;
    // aerodynamic drag of the chassis (SetAerodynamicDrag): drag coefficient, reference area, air density
    double aero_cd = 0, aero_area = 0, aero_rho = 1.225;

    void Sync(double t) {
        if (live_override) {
            inputs.m_throttle = ChClamp(live_inputs.m_throttle, 0.0, 1.0);
            inputs.m_steering = ChClamp(live_inputs.m_steering, -1.0, 1.0);
            inputs.m_braking = ChClamp(live_inputs.m_braking, 0.0, 1.0);
            inputs.m_clutch = ChClamp(live_inputs.m_clutch, 0.0, 1.0);
        } else if (driver) {
            driver->Synchronize(t);
            inputs = driver->GetInputs();
        } else {
            inputs.m_throttle = f_throttle ? ChClamp(f_throttle->GetVal(t), 0.0, 1.0) : 0.0;
            inputs.m_steering = f_steer ? ChClamp(f_steer->GetVal(t), -1.0, 1.0) : 0.0;
            inputs.m_braking = f_brake ? ChClamp(f_brake->GetVal(t), 0.0, 1.0) : 0.0;
        }
        if (live_session && has_prev && t >= t_prev) {
            const double d = kLiveSteerRate * (t - t_prev);
            inputs.m_steering = ChClamp(inputs.m_steering, steer_prev - d, steer_prev + d);
        }
        steer_prev = inputs.m_steering;
        t_prev = t;
        has_prev = true;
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

// --------------------------------------------------------------- external OMP shaft powertrain adapter
//
// Couples an external 1D OMP ChShaft (`m_ext_shaft`) directly to a Chrono::Vehicle driveline via
// Chrono's standard ChPowertrainAssembly interface using a ChShaftsGearbox (same coupling pattern
// as ChAutomaticTransmissionShafts):
//   * Kinematics:  w_driveshaft = ratio * w_ext_shaft
//   * Kinetics:    tau_driveshaft = GetReaction2(),  tau_reaction_on_ext = GetReaction1() = -ratio * tau_driveshaft
//   * Power:       P_ext = tau_ext * w_ext_shaft == tau_driveshaft * w_driveshaft (lossless as h -> 0)
// The auxiliary driveshaft inertia is scaled to vehicle mass (clamp(1e-4 * m_veh, 1e-4, 0.5) kg*m^2)
// so the coupled parallel inertia J_ext * J_d / (J_ext + ratio^2 * J_d) stays well below the
// driveline inertia for unconditional step stability across all external shaft inertias.

class OmpExternalShaftEngine : public ChEngine {
  public:
    OmpExternalShaftEngine(std::shared_ptr<ChShaft> ext_shaft)
        : ChEngine("OmpExternalShaftEngine"), m_ext_shaft(std::move(ext_shaft)) {}

    std::string GetTemplateName() const override { return "OmpExternalShaftEngine"; }
    double GetMotorSpeed() const override { return m_ext_shaft ? m_ext_shaft->GetPosDt() : 0.0; }
    double GetOutputMotorshaftTorque() const override { return m_gears ? -m_gears->GetReaction1() : 0.0; }
    void SetGears(std::shared_ptr<ChShaftsGearbox> gears) { m_gears = std::move(gears); }

  protected:
    void Synchronize(double time, const DriverInputs& driver_inputs, double motorshaft_speed) override {}
    void PopulateComponentList() override {}

  private:
    std::shared_ptr<ChShaft> m_ext_shaft;
    std::shared_ptr<ChShaftsGearbox> m_gears;
};

class OmpExternalShaftTransmission : public ChAutomaticTransmission {
  public:
    OmpExternalShaftTransmission(std::shared_ptr<ChShaft> ext_shaft, double ratio, double driveshaft_inertia)
        : ChAutomaticTransmission("OmpExternalShaftTransmission"),
          m_ext_shaft(std::move(ext_shaft)),
          m_ratio(ratio),
          m_driveshaft_inertia(driveshaft_inertia) {}

    ~OmpExternalShaftTransmission() override {
        if (!m_gears)
            return;
        auto sys = m_gears->GetSystem();
        if (!sys)
            return;
        if (m_driveshaft)
            sys->Remove(m_driveshaft);
        sys->Remove(m_gears);
    }

    std::string GetTemplateName() const override { return "OmpExternalShaftTransmission"; }
    bool HasTorqueConverter() const override { return false; }
    double GetTorqueConverterSlippage() const override { return 0.0; }
    double GetTorqueConverterInputTorque() const override { return 0.0; }
    double GetTorqueConverterOutputTorque() const override { return 0.0; }
    double GetTorqueConverterOutputSpeed() const override { return 0.0; }
    double GetOutputDriveshaftTorque() const override { return m_gears ? m_gears->GetReaction2() : 0.0; }
    double GetOutputMotorshaftSpeed() const override { return m_ext_shaft ? m_ext_shaft->GetPosDt() : 0.0; }
    double GetChassisReactionTorque() const override {
        return m_gears ? m_gears->GetTorqueReactionOnBody().x() : 0.0;
    }
    std::shared_ptr<ChShaftsGearbox> GetGears() const { return m_gears; }

  protected:
    void SetGearRatios(std::vector<double>& fwd, double& rev) override {
        rev = -std::abs(m_ratio);
        fwd.push_back(m_ratio);
    }

    void OnGearShift() override {
        if (m_gears)
            m_gears->SetTransmissionRatio(m_current_gear_ratio);
    }

    void OnNeutralShift() override {
        if (m_gears)
            m_gears->SetTransmissionRatio(m_current_gear_ratio);
    }

    void Initialize(std::shared_ptr<ChChassis> chassis) override {
        ChTransmission::Initialize(chassis);
        ChSystem* sys = chassis->GetBody()->GetSystem();
        m_driveshaft = chrono_types::make_shared<ChShaft>();
        m_driveshaft->SetInertia(m_driveshaft_inertia);
        sys->AddShaft(m_driveshaft);

        ChVector3d dir(1, 0, 0);
        m_gears = chrono_types::make_shared<ChShaftsGearbox>();
        m_gears->Initialize(m_ext_shaft, m_driveshaft, chassis->GetBody(), dir);
        m_gears->SetTransmissionRatio(m_current_gear_ratio);
        sys->Add(m_gears);
    }

    void InitializeShaftSpeeds(double driveshaft_speed) override {
        if (m_driveshaft) {
            m_driveshaft->SetPosDt(driveshaft_speed);
            m_driveshaft->SetAppliedLoad(0.0);
        }
        if (m_ext_shaft && std::abs(m_ratio) > 1e-12 && driveshaft_speed != 0.0 && m_ext_shaft->GetPosDt() == 0.0)
            m_ext_shaft->SetPosDt(driveshaft_speed / m_ratio);
    }

    void Synchronize(double time,
                     const DriverInputs& driver_inputs,
                     double motorshaft_torque,
                     double driveshaft_speed) override {
        if (m_driveshaft) {
            m_driveshaft->SetPosDt(driveshaft_speed);
            // Balance the gearbox output reaction torque with the equal-and-opposite driveline
            // load so m_driveshaft does not have to slip by Δω = τ·h / J_d each step to transmit
            // steady torque (unconditionally Schur-stable for J_parallel < 4·J_v, spectral radius
            // sqrt(J_s / (J_s + r^2·J_d)) < 1, zero steady-state velocity slip and numerical loss).
            if (m_gears)
                m_driveshaft->SetAppliedLoad(-m_gears->GetReaction2());
        }
    }

    void PopulateComponentList() override {
        if (m_driveshaft)
            m_components.shafts.push_back(m_driveshaft);
    }

  private:
    std::shared_ptr<ChShaft> m_ext_shaft;
    std::shared_ptr<ChShaft> m_driveshaft;
    std::shared_ptr<ChShaftsGearbox> m_gears;
    double m_ratio;
    double m_driveshaft_inertia;
};

static ChCoordsys<> InitCsys(const double init[5]) {
    return ChCoordsys<>(ChVector3d(init[0], init[1], init[2]), QuatFromAngleZ(init[3] * CH_DEG_TO_RAD));
}

// Initial speed of a wheeled vehicle: Chrono::Vehicle gives the chassis, all other bodies of the vehicle
// (ChWheeledVehicle::Initialize) and, through the SetInitWheelAngVel setters before Initialize, the wheels, axle shafts
// and the shafts of driveline, transmission and engine (ChVehicle::InitializePowertrain) their initial speeds. The
// bridge only has to give the wheel angular speed v / r, r being the tire radius, which is not known before Initialize:
// for the predefined models it comes from a probe vehicle in a temporary system, for vehicles from JSON files from the
// tire template (deformable tires: their unloaded radius). Chrono gives the nodes of deformable tires the velocity of
// their spinning wheel, and tracked vehicles their track motion (ChTrackAssembly::Initialize).

// Subsystem options of a predefined wheeled model (the same for the vehicle and its probe).
template <class M>
static void ConfigureWheeled(M& m, ChSystem* sys, const std::function<double(int, double)>& O) {
    m.SetContactMethod(dynamic_cast<ChSystemNSC*>(sys) ? ChContactMethod::NSC : ChContactMethod::SMC);
    if constexpr (HasTire<M>::value)
        m.SetTireType(pick(kTires, O(0, 0)));
    if constexpr (HasEngine<M>::value)
        m.SetEngineType(pick(kEngines, O(1, 0)));
    if constexpr (HasTrans<M>::value)
        m.SetTransmissionType(pick(kTrans, O(2, 0)));
    if constexpr (HasDrive<M>::value)
        m.SetDriveType(pick(kDrives, O(3, 0)));
    else if constexpr (HasDriveline<M>::value)
        m.SetDrivelineType(pick(kDrives, O(3, 0)));
    if constexpr (HasBrake<M>::value)
        m.SetBrakeType(pick(kBrakes, O(4, 0)));
    if constexpr (HasSteering<M>::value)
        m.SetSteeringType(pick(kSteer, O(5, 0)));
}

// Effective rolling radius of every wheel position (index 2 * axle + side, left = 0, the layout of the initial wheel
// angular velocities) of a payload-free vehicle `pv` standing on
// flat rigid ground in the temporary system `tmp`, with zero driver inputs. The tire models compute their longitudinal
// slip with R_eff = R - delta / 3 (Rill; Pac89: R - delta), delta being the static deflection, and report it from
// GetRadius() only after the first in-contact Synchronize: the vehicle is let settle for 0.8 s (400 steps of 2 ms, the
// ground touching the tires at the start). Rigid and deformable tires keep their unloaded radius (no settling run).
// Dual wheels (inner and outer wheel of an axle side) share one spindle and one angular velocity: their radii are
// averaged into the one entry of that axle side. Empty when a tire is missing.
static std::vector<double> SettledTireRadii(ChSystem& tmp,
                                            ChWheeledVehicle& pv,
                                            const std::function<void(double, const DriverInputs&, const ChTerrain&)>& sync,
                                            const std::function<void(double)>& advance) {
    const auto& axles = pv.GetAxles();
    std::vector<double> radius(2 * axles.size(), 0.0);
    std::vector<int> count(2 * axles.size(), 0);
    std::vector<double> unloaded;
    double h = 1e30;
    for (size_t a = 0; a < axles.size(); a++)
        for (auto& wheel : axles[a]->GetWheels()) {
            auto tire = wheel->GetTire();
            if (!tire)
                return {};
            double r = tire->GetRadius();
            size_t k = 2 * a + (wheel->GetSide() == VehicleSide::LEFT ? 0 : 1);
            radius[k] += r;
            count[k]++;
            h = std::min(h, wheel->GetSpindle()->GetPos().z() - r);
        }
    for (size_t k = 0; k < radius.size(); k++)
        if (count[k] > 1)
            radius[k] /= count[k];
    unloaded = radius;
    // rigid tires (collision shapes) roll on their geometric radius; deformable tires on their unloaded radius (a
    // settling run of the FEA tires would be expensive, the slip of the first steps is small)
    bool rigid = false;
    for (auto& axle : axles)
        for (auto& wheel : axle->GetWheels())
            rigid = rigid || std::dynamic_pointer_cast<ChRigidTire>(wheel->GetTire()) != nullptr ||
                    std::dynamic_pointer_cast<ChDeformableTire>(wheel->GetTire()) != nullptr;
    if (rigid)
        return radius;
    RigidTerrain terrain(&tmp);
    terrain.AddPatch(ChContactMaterial::DefaultMaterial(ChContactMethod::SMC), ChCoordsys<>(ChVector3d(0, 0, h), QUNIT), 60, 60, 1, false, 1, false);
    terrain.Initialize();
    DriverInputs in;
    in.m_throttle = in.m_steering = in.m_braking = 0;
    const double step = 2e-3;
    double t = 0;
    for (int i = 0; i < 400; i++) {
        terrain.Synchronize(t);
        sync(t, in, terrain);
        terrain.Advance(step);
        advance(step);
        tmp.DoStepDynamics(step);
        t += step;
    }
    std::vector<double> settled(radius.size(), 0.0);
    for (size_t a = 0; a < axles.size(); a++)
        for (auto& wheel : axles[a]->GetWheels())
            settled[2 * a + (wheel->GetSide() == VehicleSide::LEFT ? 0 : 1)] += wheel->GetTire()->GetRadius();
    for (size_t k = 0; k < radius.size(); k++) {
        double r = count[k] > 0 ? settled[k] / count[k] : 0.0;
        // keep the unloaded radius when the settled one is not plausible (a vehicle that did not settle)
        radius[k] = (r > 0.8 * unloaded[k] && r <= unloaded[k] * 1.001) ? r : unloaded[k];
    }
    return radius;
}

// Saves the default collision envelope and margin (static state of ChCollisionModel, which the ChSystemSMC constructor
// resets) and restores them when it goes out of scope. Declare it before MakeProbeSystem, so that the temporary system
// does not change the collision settings of the model that is being built.
struct CollisionDefaultsGuard {
    double envelope = ChCollisionModel::GetDefaultSuggestedEnvelope();
    double margin = ChCollisionModel::GetDefaultSuggestedMargin();
    ~CollisionDefaultsGuard() {
        ChCollisionModel::SetDefaultSuggestedEnvelope(envelope);
        ChCollisionModel::SetDefaultSuggestedMargin(margin);
    }
};

// The temporary system of a probe vehicle: SMC contact, linearized implicit Euler and SparseQR (as OMP uses for wheeled
// vehicles), with the gravity of the model.
static std::unique_ptr<ChSystem> MakeProbeSystem(ChSystem* sys) {
    std::unique_ptr<ChSystem> tmp(new ChSystemSMC);
    tmp->SetGravitationalAcceleration(sys->GetGravitationalAcceleration());
    tmp->SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    tmp->SetSolverType(ChSolver::Type::SPARSE_QR);
    return tmp;
}

// Initial wheel angular speeds v / R_eff of a predefined model (per wheel, axle 0 left, axle 0 right, ...), from a probe
// vehicle of the same model and options that settles on flat ground (deformable tires: unloaded radius).
template <class M>
static std::vector<double> ProbeWheelSpeeds(ChSystem* sys, const std::function<double(int, double)>& O, double v0) {
    CollisionDefaultsGuard collision_defaults;
    auto tmp = MakeProbeSystem(sys);
    std::vector<double> omega;
    {
        M probe(tmp.get());
        ConfigureWheeled(probe, tmp.get(), O);
        probe.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT));
        probe.Initialize();
        auto radius = SettledTireRadii(
            *tmp, probe.GetVehicle(), [&](double t, const DriverInputs& in, const ChTerrain& terrain) { probe.Synchronize(t, in, terrain); },
            [&](double h) { probe.Advance(h); });
        for (double r : radius)
            omega.push_back(r > 0 ? v0 / r : 0.0);
    }
    return omega;
}

template <class M>
static std::shared_ptr<VehicleBase> MakeWheeled(ChSystem* sys, const double* o, int no, const double init[5]) {
    std::function<double(int, double)> O = [=](int i, double d) { return i < no ? o[i] : d; };
    auto w = std::make_shared<WheeledModel<M>>();
    w->m = std::make_unique<M>(sys);
    M& m = *w->m;
    ConfigureWheeled(m, sys, O);
    m.SetChassisFixed(O(6, 0) > 0.5);
    m.SetInitPosition(InitCsys(init));
    m.SetInitFwdVel(init[4]);
    if (init[4] != 0 && O(6, 0) <= 0.5) {
        // wheels (and the driveline shafts) start rolling at v / R_eff
        auto omega = ProbeWheelSpeeds<M>(sys, O, init[4]);
        if (!omega.empty()) {
            while (omega.size() < 4)
                omega.push_back(omega.empty() ? 0.0 : omega.back());
            m.SetInitWheelAngVel(omega);
        }
    }
    m.Initialize();
    // The 6WD shafts driveline is a 6x4 (central differential to the two rear axles) until its hang-on clutch is locked,
    // which gives the front axle its share of the driveshaft torque: the 6x6 option engages it
    if (std::dynamic_pointer_cast<ChShaftsDriveline6WD>(m.GetVehicle().GetDriveline()))
        m.GetVehicle().LockCentralDifferential(0, true);
    m.SetChassisVisualizationType(VisualizationType::NONE);
    return w;
}

template <class M>
static std::shared_ptr<VehicleBase> MakeTracked(ChSystem* sys, const double* o, int no, const double init[5]) {
    auto O = [&](int i, double d = 0) { return i < no ? o[i] : d; };
    // With an initial speed, Chrono starts the track in a steady motion without slip (shoes of the lower run at rest,
    // upper run at twice the hull speed, sprocket, idler and road wheels spinning) and the driveline and power train
    // shafts at the corresponding speeds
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
    if constexpr (HasDrivelineTV<M>::value) {
        // the Marder model has no braked-differential-steering driveline (Marder_Vehicle leaves it unimplemented:
        // the vehicle would have no driveline), only the simple one
        bool simple = O(3) > 0.5 || std::is_same<M, marder::Marder>::value;
        m.SetDrivelineType(simple ? DrivelineTypeTV::SIMPLE : DrivelineTypeTV::BDS);
    }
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

// Paths of the path-follower driver, in the heading frame of the vehicle at the start (x forward `fwd`, y to the
// left `left`): OMP's own copies of Chrono's CirclePath and DoubleLaneChangePath (ChVehiclePath.cpp) that follow the
// initial heading and are long enough for the run (`need` > 0: the path is at least that long).

// Circle of the given radius after an initial straight run, `turns` times around, at least `need` long.
static std::shared_ptr<ChBezierCurve> OmpCirclePath(const ChVector3d& start,
                                                    const ChVector3d& fwd,
                                                    const ChVector3d& left,
                                                    double radius,
                                                    double run,
                                                    bool left_turn,
                                                    double need) {
    double lt = left_turn ? +1.0 : -1.0;
    double factor = radius * (4.0 / 3.0) * std::tan(CH_PI / 8);
    int turns = 2;
    if (need > 0)
        turns = std::max(turns, (int)std::ceil((need - run) / (CH_2PI * radius)));
    auto at = [&](double x, double y) { return start + fwd * x + left * y; };
    std::vector<ChVector3d> points, inCV, outCV;
    auto add = [&](const ChVector3d& P, const ChVector3d& in, const ChVector3d& out) {
        points.push_back(P);
        inCV.push_back(in);
        outCV.push_back(out);
    };
    ChVector3d P1 = at(run, 0), P2 = at(run + radius, lt * radius), P3 = at(run, 2 * lt * radius), P4 = at(run - radius, lt * radius);
    add(at(0, 0), at(0, 0), at(factor, 0));
    for (int i = 0; i < turns; i++) {
        add(P1, at(run - factor, 0), at(run + factor, 0));
        add(P2, at(run + radius, lt * (radius - factor)), at(run + radius, lt * (radius + factor)));
        add(P3, at(run + factor, 2 * lt * radius), at(run - factor, 2 * lt * radius));
        add(P4, at(run - radius, lt * (radius + factor)), at(run - radius, lt * (radius - factor)));
    }
    add(P1, at(run - factor, 0), at(run + factor, 0));
    return chrono_types::make_shared<ChBezierCurve>(points, inCV, outCV);
}

// Double lane change: `run` straight, `ramp` to the lane at lateral offset `width` (signed, to the left), `length` in the
// lane, `ramp` back, then a final straight run of `run` or longer so that the whole path is at least `need` long.
static std::shared_ptr<ChBezierCurve> OmpDoubleLaneChangePath(const ChVector3d& start,
                                                              const ChVector3d& fwd,
                                                              const ChVector3d& left,
                                                              double ramp,
                                                              double width,
                                                              double length,
                                                              double run,
                                                              double need) {
    double run_out = std::max(run, need - (run + 2 * ramp + length));
    ChVector3d offset = fwd * (length * CH_1_3);
    std::vector<ChVector3d> points, inCV, outCV;
    auto add = [&](double x, double y) {
        ChVector3d P = start + fwd * x + left * y;
        points.push_back(P);
        inCV.push_back(P - offset);
        outCV.push_back(P + offset);
    };
    add(0, 0);
    add(run, 0);
    add(run + ramp, width);
    add(run + ramp + length, width);
    add(run + 2 * ramp + length, 0);
    add(run + 2 * ramp + length + run_out, 0);
    return chrono_types::make_shared<ChBezierCurve>(points, inCV, outCV);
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
            // wheels rolling at v / R_eff: from a probe vehicle built from the same files, settled on flat ground
            if (init[4] != 0 && !fixed && tire_json && *tire_json) {
                CollisionDefaultsGuard collision_defaults;
                auto tmp = MakeProbeSystem(sys);
                std::vector<double> omega;
                {
                    WheeledVehicle probe(tmp.get(), std::string(json ? json : ""));
                    probe.Initialize(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT), 0);
                    for (auto& axle : probe.GetAxles())
                        for (auto& wheel : axle->GetWheels())
                            probe.InitializeTire(ReadTireJSON(tire_json), wheel, VisualizationType::NONE);
                    auto radius = SettledTireRadii(
                        *tmp, probe, [&](double t, const DriverInputs& in, const ChTerrain& terrain) { probe.Synchronize(t, in, terrain); },
                        [&](double h) { probe.Advance(h); });
                    for (double r : radius)
                        omega.push_back(r > 0 ? init[4] / r : 0.0);
                }
                if (omega.size() == 2 * jv->v->GetAxles().size())
                    jv->v->SetInitWheelAngVel(omega);
            }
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
    // iterative VI solvers (Barzilai-Borwein etc.): 150 iterations per step are enough for a tracked vehicle (Chrono's
    // demo_VEH_M113 uses 100; the 600 of the default only cost time: same speed within 1 % in a comparison run)
    s->vi_iteration_cap = 150;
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
            ChVector3d left(-std::sin(yaw), std::cos(yaw), 0);
            // length the run needs (appended parameter, 0 for models saved before: the path is as given)
            double need = P(4, 0.0);
            std::shared_ptr<ChBezierCurve> path;
            int shape = (int)P(0);
            if (shape == 1)
                path = OmpCirclePath(start, fwd, left, P(2, 20), P(1, 20), P(3) >= 0, need);
            else if (shape == 2)
                path = OmpDoubleLaneChangePath(start, fwd, left, 13.5, P(3, 4.0), 11.0, P(1, 50), need);
            else
                path = StraightLinePath(start, start + fwd * std::max(P(1, 200), need), 1);
            double speed = s->Fn(fn1, 10.0)->GetVal(0);
            auto d = chrono_types::make_shared<ChPathFollowerDriver>(veh, path, "path", speed);
            d->GetSteeringController().SetLookAheadDistance(5);
            d->GetSteeringController().SetGains(0.8, 0, 0);
            // P-only speed control holds a constant offset below the target (the throttle that balances drag and
            // rolling resistance needs an error), so a PI controller is used. Loop: dv/dt = G·u − d with the throttle
            // gain G = dF/du / m ≈ 6 m/s² for the sedan (measured from its recovery transient: time constant
            // 1/(G·Kp) = 0.4 s with Kp = 0.4; 2–3 m/s² for the heavier models) and d ≈ 0.5–0.9 m/s² (drag at speed):
            // s² + G·Kp·s + G·Ki = 0. Kp = 0.6, Ki = 0.5 gives wn = sqrt(G·Ki) = 1.7 rad/s, damping G·Kp/(2·wn) = 1.0
            // (sedan; 0.6 for G = 2.5, stable up to G ≈ 15), and a peak speed error d / (e·wn) ≈ 0.12–0.2 m/s for the
            // drag step. Anti-windup: the integral is cleared while the error exceeds 1 m/s (P term below 0.6, i.e.
            // not saturated): no windup during an acceleration or a large target change.
            d->GetSpeedController().SetGains(0.6, 0.5, 0);
            auto fs = s->Fn(fn1, 10.0);
            ChVehicle* vp = &veh;
            s->prestep.push_back([d, fs, vp](double t) {
                double target = fs->GetVal(t);
                d->SetDesiredSpeed(target);
                auto& sc = d->GetSpeedController();
                if (std::abs(target - sc.GetCurrentSpeed()) > 1.0)
                    sc.Reset(vp->GetRefFrame());
            });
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

int omp_vehicle_set_aero(OmpSys* s, int vehicle, double cd, double area, double rho) {
    OMP_TRY
    auto& vb = GetVeh(s, vehicle);
    if (cd <= 0)
        return 0;
    vb.Veh().GetChassis()->SetAerodynamicDrag(cd, area, rho);
    vb.aero_cd = cd;
    vb.aero_area = area;
    vb.aero_rho = rho;
    return 0;
    OMP_CATCH(-1)
}

int omp_vehicle_set_inputs(OmpSys* s, int vehicle, int enable, double throttle, double steering, double braking) {
    OMP_TRY
    auto& vb = GetVeh(s, vehicle);
    vb.live_override = (enable != 0);
    vb.live_session = true;
    vb.live_inputs.m_throttle = ChClamp(throttle, 0.0, 1.0);
    vb.live_inputs.m_steering = ChClamp(steering, -1.0, 1.0);
    vb.live_inputs.m_braking = ChClamp(braking, 0.0, 1.0);
    vb.live_inputs.m_clutch = 0.0;
    return 0;
    OMP_CATCH(-1)
}

int omp_vehicle_set_drive_mode(OmpSys* s, int vehicle, int mode) {
    OMP_TRY
    auto& vb = GetVeh(s, vehicle);
    auto pt = vb.Veh().GetPowertrainAssembly();
    auto tr = pt ? pt->GetTransmission() : nullptr;
    auto at = std::dynamic_pointer_cast<ChAutomaticTransmission>(tr);
    if (!at)
        return 1;
    ChAutomaticTransmission::DriveMode dm = ChAutomaticTransmission::DriveMode::FORWARD;
    if (mode == 1)
        dm = ChAutomaticTransmission::DriveMode::NEUTRAL;
    else if (mode == 2)
        dm = ChAutomaticTransmission::DriveMode::REVERSE;
    at->SetDriveMode(dm);
    return 0;
    OMP_CATCH(-1)
}

int omp_vehicle_attach_shaft(OmpSys* s, int vehicle, int shaft, double ratio) {
    OMP_TRY
    auto& vb = GetVeh(s, vehicle);
    if (shaft < 0 || shaft >= (int)s->shafts.size() || !s->shafts[shaft])
        throw std::runtime_error("invalid shaft id for vehicle external driveline");
    if (!std::isfinite(ratio) || std::abs(ratio) <= 1e-12)
        throw std::runtime_error("vehicle external shaft ratio must be non-zero");
    auto ext_shaft = s->shafts[shaft];
    const double mass = std::max(vb.Veh().GetMass(), 1.0);
    const double j_d = std::clamp(1e-4 * mass, 1e-4, 0.5);
    auto engine = chrono_types::make_shared<OmpExternalShaftEngine>(ext_shaft);
    auto trans = chrono_types::make_shared<OmpExternalShaftTransmission>(ext_shaft, ratio, j_d);
    auto pt = chrono_types::make_shared<ChPowertrainAssembly>(engine, trans);
    vb.Veh().InitializePowertrain(pt);
    engine->SetGears(trans->GetGears());
    return 0;
    OMP_CATCH(-1)
}

int omp_vehicle_has_converter(OmpSys* s, int vehicle) {
    if (vehicle < 0 || vehicle >= (int)s->vehicles.size())
        return 0;
    try {
        auto at = std::dynamic_pointer_cast<ChAutomaticTransmission>(s->vehicles[vehicle]->Veh().GetTransmission());
        return at && at->HasTorqueConverter() ? 1 : 0;
    } catch (...) {
        return 0;
    }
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
        // largest track shoe tension of each track (tracked vehicles)
        double tension[2] = {0, 0};
        if (auto tv = vb.Tracked()) {
            for (int k = 0; k < 2; k++) {
                auto ta = tv->GetTrackAssembly(k == 0 ? LEFT : RIGHT);
                if (!ta)
                    continue;
                for (size_t i = 0; i < ta->GetNumTrackShoes(); i++)
                    tension[k] = std::max(tension[k], ta->GetTrackShoeTension(i).Length());
            }
        }
        // chassis aerodynamic drag, as applied by ChChassis::SetAerodynamicDrag (along the chassis x axis)
        double drag = 0;
        if (vb.aero_cd > 0) {
            auto cb = veh.GetChassisBody();
            double vx = cb->TransformDirectionParentToLocal(cb->GetPosDt()).x();
            drag = 0.5 * vb.aero_cd * vb.aero_area * vb.aero_rho * vx * vx;
        }
        double roll_rate = 0, pitch_rate = 0, yaw_rate = 0;
        ChVector3d acc_loc(0, 0, 0);
        if (auto ch = veh.GetChassis()) {
            roll_rate = ch->GetRollRate();
            pitch_rate = ch->GetPitchRate();
            yaw_rate = ch->GetYawRate();
            // Direct chassis-frame kinematic acceleration (X forward, Y left, Z up) [m/s^2]
            acc_loc = ch->GetPointAcceleration(VNULL);
        } else if (auto cb = veh.GetChassisBody()) {
            const auto& ref = cb->GetFrameRefToAbs();
            const auto wl = ref.GetAngVelLocal();
            roll_rate = wl.x();
            pitch_rate = wl.y();
            yaw_rate = wl.z();
            acc_loc = ref.TransformDirectionParentToLocal(ref.GetPosDt2());
        }
        // torque converter of an automatic transmission
        double tc[4] = {0, 0, 0, 0};
        if (auto at = std::dynamic_pointer_cast<ChAutomaticTransmission>(veh.GetTransmission()))
            if (at->HasTorqueConverter()) {
                tc[0] = at->GetTorqueConverterSlippage();
                tc[1] = at->GetTorqueConverterInputTorque();
                tc[2] = at->GetTorqueConverterOutputTorque();
                tc[3] = at->GetTorqueConverterOutputSpeed();
            }
        v = {p.x(), p.y(), p.z(), vel.x(), vel.y(), vel.z(), veh.GetSpeed(), e.z(), e.y(), e.x(), es, et, gear,
             vb.inputs.m_throttle, vb.inputs.m_steering, vb.inputs.m_braking, dt, tq, spr[0], spr[1], sprq[0], sprq[1],
             tension[0], tension[1], drag, roll_rate, pitch_rate, tc[0], tc[1], tc[2], tc[3],
             yaw_rate, acc_loc.x(), acc_loc.y(), acc_loc.z(), 0.0, 0.0, 0.0, 0.0};
        auto scm = std::dynamic_pointer_cast<SCMTerrain>(vb.terrain);
        if (auto wv = vb.Wheeled()) {
            const auto& ref = veh.GetChassisBody()->GetFrameRefToAbs();
            auto dl = wv->GetDriveline();
            auto wheels = OutputWheels(*wv);
            bool first = vb.spindle_z0.empty();
            double fz_front = 0.0, fz_rear = 0.0, fz_left = 0.0, fz_right = 0.0;
            double fx_front = 0.0, fy_front = 0.0, mu_fz_front = 0.0;
            double fx_rear = 0.0, fy_rear = 0.0, mu_fz_rear = 0.0;
            double x_front_sum = 0.0, x_rear_sum = 0.0;
            int n_front = 0, n_rear = 0;
            for (size_t k = 0; k < wheels.size(); k++) {
                int a = wheels[k].first;
                auto& wheel = wheels[k].second;
                auto axle = wv->GetAxle(a);
                VehicleSide side = wheel->GetSide();
                auto spindle = wheel->GetSpindle();
                double om = spindle->GetAngVelLocal().y();
                double fx = 0, fy = 0, fz = 0, mx = 0, my = 0, mz = 0, sl = 0, sa = 0, camber = 0, defl = 0;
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
                    camber = t->GetCamberAngle();
                    defl = t->GetDeflection();
                }
                double mu = 0.9;
                if (vb.terrain) {
                    const double m_val = (double)vb.terrain->GetCoefficientFriction(spindle->GetPos());
                    if (std::isfinite(m_val) && m_val > 1e-6)
                        mu = m_val;
                }
                const double fric_util = (fz > 1.0 && mu > 1e-6) ? (std::hypot(fx, fy) / (mu * fz)) : 0.0;
                // steer angle: heading of the spin axis (spindle Y) in the chassis frame
                auto axis = ref.TransformDirectionParentToLocal(spindle->GetRotMat().GetAxisY());
                double steer = std::atan2(-axis.x(), axis.y());
                // wheel travel: spindle height in the chassis frame relative to the first output (up = jounce)
                const ChVector3d sp_loc = ref.TransformPointParentToLocal(spindle->GetPos());
                double z = sp_loc.z();
                if (first)
                    vb.spindle_z0.push_back(z);
                double travel = k < vb.spindle_z0.size() ? z - vb.spindle_z0[k] : 0;
                if (a == 0) {
                    fz_front += fz;
                    fx_front += fx;
                    fy_front += fy;
                    mu_fz_front += mu * std::max(0.0, fz);
                    x_front_sum += sp_loc.x();
                    ++n_front;
                } else {
                    fz_rear += fz;
                    fx_rear += fx;
                    fy_rear += fy;
                    mu_fz_rear += mu * std::max(0.0, fz);
                    x_rear_sum += sp_loc.x();
                    ++n_rear;
                }
                if (side == LEFT)
                    fz_left += fz;
                else
                    fz_right += fz;
                double fs = 0, fd = 0, tb = 0, td = 0;
                if (axle->m_suspension)
                    SuspensionForces(*axle->m_suspension, side, fs, fd);
                if (auto br = axle->GetBrake(side))
                    tb = br->GetBrakeTorque();
                if (dl)
                    td = dl->GetSpindleTorque(a, side);
                // SCM terrain: sinkage of the soil node under the spindle
                double sink = scm ? scm->GetNodeInfo(spindle->GetPos()).sinkage : 0.0;
                v.insert(v.end(), {om, fx, fy, fz, sl, sa, mx, my, mz, steer, travel, fs, fd, tb, td, camber, defl, fric_util, sink});
            }
            // Longitudinal load transfer front-to-rear [N] (positive under forward acceleration)
            // using static COM weight split between front and rear axles; lateral load transfer [N]
            // left-to-right (positive in a left turn, a_lat > 0).
            const double fz_tot = fz_front + fz_rear;
            double delta_fz_long = 0.0;
            if (n_front > 0 && n_rear > 0 && fz_tot > 1.0) {
                const double x_f = x_front_sum / (double)n_front;
                const double x_r = x_rear_sum / (double)n_rear;
                const double wb = x_f - x_r;
                if (wb > 1e-3) {
                    const double x_com = veh.GetChassisBody()->GetFrameCOMToRef().GetPos().x();
                    const double w_rear = ChClamp((x_f - x_com) / wb, 0.0, 1.0);
                    delta_fz_long = fz_rear - w_rear * fz_tot;
                }
            }
            const double delta_fz_lat = 0.5 * (fz_right - fz_left);
            const double front_util = (mu_fz_front > 1.0) ? (std::hypot(fx_front, fy_front) / mu_fz_front) : 0.0;
            const double rear_util = (mu_fz_rear > 1.0) ? (std::hypot(fx_rear, fy_rear) / mu_fz_rear) : 0.0;
            v[35] = delta_fz_long;
            v[36] = delta_fz_lat;
            v[37] = front_util;
            v[38] = rear_util;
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
