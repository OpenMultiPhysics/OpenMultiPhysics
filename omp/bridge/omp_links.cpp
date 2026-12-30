// =============================================================================
// omp_links — joints, TSDA/RSDA springs, bushings, custom body/node loads,
// motors, hydraulics, 3D couplings, shafts, gears, clutches, brakes,
// freewheels, drivelines, and FEM-specific links.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "chrono/fea/ChElementBeamIGA.h"
#include "chrono/fea/ChLinkBeamIGAFrame.h"
#include "chrono/fea/ChLinkNodeFace.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChLinkNodeSlopeFrame.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/functions/ChFunctionPositionXYZFunctions.h"
#include "chrono/functions/ChFunctionRotationAxis.h"
#include "chrono/geometry/ChLineBSpline.h"
#include "chrono/physics/ChHydraulicActuator.h"
#include "chrono/physics/ChLinkDistance.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkLockBrake.h"
#include "chrono/physics/ChLinkLockClearance.h"
#include "chrono/physics/ChLinkLockGear.h"
#include "chrono/physics/ChLinkLockLinActuator.h"
#include "chrono/physics/ChLinkLockPointSpline.h"
#include "chrono/physics/ChLinkLockPulley.h"
#include "chrono/physics/ChLinkLockScrew.h"
#include "chrono/physics/ChLinkLockTrajectory.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChLinkMotionImposed.h"
#include "chrono/physics/ChLinkMotorLinearDriveline.h"
#include "chrono/physics/ChLinkMotorLinearForce.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"
#include "chrono/physics/ChLinkMotorLinearSpeed.h"
#include "chrono/physics/ChLinkMotorRotationAngle.h"
#include "chrono/physics/ChLinkMotorRotationDriveline.h"
#include "chrono/physics/ChLinkMotorRotationSpeed.h"
#include "chrono/physics/ChLinkMotorRotationTorque.h"
#include "chrono/physics/ChLinkRSDA.h"
#include "chrono/physics/ChLinkRevoluteSpherical.h"
#include "chrono/physics/ChLinkRevoluteTranslational.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChLinkUniversal.h"
#include "chrono/physics/ChLoadHydrodynamics.h"
#include "chrono/physics/ChLoadsBody.h"
#include "chrono/physics/ChShaftBodyConstraint.h"
#include "chrono/physics/ChShaftsAppliedTorque.h"
#include "chrono/physics/ChShaftsClutch.h"
#include "chrono/physics/ChShaftsFreewheel.h"
#include "chrono/physics/ChShaftsGear.h"
#include "chrono/physics/ChShaftsGearbox.h"
#include "chrono/physics/ChShaftsGearboxAngled.h"
#include "chrono/physics/ChShaftsLoads.h"
#include "chrono/physics/ChShaftsMotorLoad.h"
#include "chrono/physics/ChShaftsMotorPosition.h"
#include "chrono/physics/ChShaftsMotorSpeed.h"
#include "chrono/physics/ChShaftsPlanetary.h"
#include "chrono/physics/ChShaftsThermalEngine.h"
#include "chrono/physics/ChShaftsTorqueConverter.h"
#include "chrono/physics/ChShaftsTorsionSpring.h"

using namespace chrono;
using namespace chrono::fea;
using namespace omp;

// Concentrated body force or torque applied via ChLoadContainer so that global-frame forces
// acting at global application points re-evaluate (point - pos(q)) x F and R(q)^T at every
// Newton iterate q(T+h), rather than freezing the lever arm and body-local torque at q(T).
class OmpLoadBody : public ChLoadCustom {
  public:
    OmpLoadBody(const OmpSys* sys, std::shared_ptr<ChBody> body, std::shared_ptr<ChFunction> fn,
                const ChVector3d& dir, const ChVector3d& point, int local_mode, bool is_torque)
        : ChLoadCustom(body),
          m_sys(sys),
          m_fn(std::move(fn)),
          m_dir(dir),
          m_point(point),
          m_local(local_mode),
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
        const bool dir_local = (m_local == 1);
        const bool pt_local = (m_local == 1 || m_local == 2);
        if (m_is_torque) {
            const ChVector3d t_scaled = m_dir * scale;
            const ChVector3d loc_torque = dir_local ? t_scaled : bodycoord.rot.RotateBack(t_scaled);
            load_Q.segment(0, 3).setZero();
            load_Q.segment(3, 3) = loc_torque.eigen();
        } else {
            const ChVector3d f_scaled = m_dir * scale;
            const ChVector3d abs_force = dir_local ? bodycoord.rot.Rotate(f_scaled) : f_scaled;
            const ChVector3d loc_torque =
                dir_local ? Vcross(m_point, f_scaled)
                          : (pt_local ? Vcross(m_point, bodycoord.rot.RotateBack(abs_force))
                                      : bodycoord.rot.RotateBack(Vcross(m_point - bodycoord.pos, abs_force)));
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
    int m_local;
    bool m_is_torque;
    double m_scale;
};

extern "C" {

int omp_body_load(OmpSys* s, int body, int is_torque, const double point[3], const double dir[3], int local, int fn) {
    OMP_TRY
    auto b = s->Body(body);
    auto f = s->Fn(fn);
    ChVector3d d = V(dir), pt = V(point);
    const int loc_mode = (local == 2) ? 2 : (local != 0 ? 1 : 0);
    if (loc_mode == 1 || loc_mode == 2) {
        // local vectors are given in the body's reference frame; ChBody coordinates are in the
        // COM frame, which differs for mesh bodies (ChBodyAuxRef)
        if (auto ar = std::dynamic_pointer_cast<ChBodyAuxRef>(b)) {
            const auto& c2r = ar->GetFrameCOMToRef();
            pt = c2r.TransformPointParentToLocal(pt);
            if (loc_mode == 1) {
                d = c2r.TransformDirectionParentToLocal(d);
            }
        }
    }
    auto load = chrono_types::make_shared<OmpLoadBody>(s, b, f, d, pt, loc_mode, is_torque != 0);
    auto lc = s->Loads();
    lc->Add(load);
    return (int)lc->GetLoadList().size() - 1;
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
        case OMP_JOINT_REVOLUTE: mate(chrono_types::make_shared<ChLinkMateRevolute>()); break;
        case OMP_JOINT_SPHERICAL: mate(chrono_types::make_shared<ChLinkMateSpherical>()); break;
        case OMP_JOINT_PRISMATIC: mate(chrono_types::make_shared<ChLinkMatePrismatic>()); break;
        case OMP_JOINT_CYLINDRICAL: mate(chrono_types::make_shared<ChLinkMateCylindrical>()); break;
        case OMP_JOINT_UNIVERSAL: {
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
        case OMP_JOINT_FIXED: mate(chrono_types::make_shared<ChLinkMateFix>()); break;
        case OMP_JOINT_DISTANCE: {
            auto l = chrono_types::make_shared<ChLinkDistance>();
            l->Initialize(fa, fb, false, V(pos), V(pos2));
            link = l;
            break;
        }
        case OMP_JOINT_PLANAR: mate(chrono_types::make_shared<ChLinkMatePlanar>()); break;
        case OMP_JOINT_PARALLEL: mate(chrono_types::make_shared<ChLinkMateParallel>()); break;
        case OMP_JOINT_ORTHOGONAL: {
            auto l = chrono_types::make_shared<ChLinkMateOrthogonal>();
            auto R = fr.GetRotMat();
            ChVector3d xb(X(0), X(1), X(2));  // axis of B (absolute); zero = X axis of the joint frame
            if (xb.Length() < 1e-12)
                xb = R.GetAxisX();
            l->Initialize(fa, fb, false, fr.GetPos(), fr.GetPos(), R.GetAxisZ(), xb.GetNormalized());
            link = l;
            break;
        }
        case OMP_JOINT_DISTANCE_Z: {
            auto l = chrono_types::make_shared<ChLinkMateDistanceZ>();
            l->Initialize(fa, fb, fr);
            l->SetDistance(X(0));
            link = l;
            break;
        }
        case OMP_JOINT_POINT_LINE: lock(chrono_types::make_shared<ChLinkLockPointLine>()); break;
        case OMP_JOINT_POINT_PLANE: lock(chrono_types::make_shared<ChLinkLockPointPlane>()); break;
        case OMP_JOINT_OLDHAM: lock(chrono_types::make_shared<ChLinkLockOldham>()); break;
        case OMP_JOINT_REVOLUTE_PRISMATIC: lock(chrono_types::make_shared<ChLinkLockRevolutePrismatic>()); break;
        case OMP_JOINT_ALIGN: lock(chrono_types::make_shared<ChLinkLockAlign>()); break;
        case OMP_JOINT_GENERIC: {
            auto l = chrono_types::make_shared<ChLinkMateGeneric>(X(0) > 0.5, X(1) > 0.5, X(2) > 0.5, X(3) > 0.5, X(4) > 0.5, X(5) > 0.5);
            mate(l);
            break;
        }
        case OMP_JOINT_REVOLUTE_LIMITS: {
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
        case OMP_JOINT_PRISMATIC_LIMITS: {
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
        case OMP_JOINT_REVOLUTE_SPHERICAL: {
            auto l = chrono_types::make_shared<ChLinkRevoluteSpherical>();
            l->Initialize(AsBody(fa, "revolute-spherical"), AsBody(fb, "revolute-spherical"), false, V(pos), V(axis), V(pos2), true);
            link = l;
            break;
        }
        case OMP_JOINT_REVOLUTE_TRANSLATIONAL: {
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

}  // extern "C"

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

extern "C" {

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

}  // extern "C"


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

    // Analytic K = -dQ/dq and R = -dQ/dv via mode 3 of the force-law callback, falling back to
    // Chrono's finite-difference ChLoadCustomMultiple::ComputeJacobian when unsupported.
    virtual void ComputeJacobian(ChState* state_x, ChStateDelta* state_w) override {
        if (!m_jacobians)
            return;
        auto mbodyA = std::dynamic_pointer_cast<ChBody>(this->loadables[0]);
        auto mbodyB = std::dynamic_pointer_cast<ChBody>(this->loadables[1]);

        ChFrameMoving<> bodycoordA, bodycoordB;
        if (state_x) {
            bodycoordA.SetCoordsys(state_x->segment(0, 7));
            bodycoordB.SetCoordsys(state_x->segment(7, 7));
        } else {
            bodycoordA.SetCoordsys(mbodyA->GetCoordsys());
            bodycoordB.SetCoordsys(mbodyB->GetCoordsys());
        }
        if (state_w) {
            bodycoordA.SetPosDt(state_w->segment(0, 3));
            bodycoordA.SetAngVelLocal(state_w->segment(3, 3));
            bodycoordB.SetPosDt(state_w->segment(6, 3));
            bodycoordB.SetAngVelLocal(state_w->segment(9, 3));
        } else {
            bodycoordA.SetCoordsysDt(mbodyA->GetCoordsysDt());
            bodycoordB.SetCoordsysDt(mbodyB->GetCoordsysDt());
        }

        frame_Aw = ChFrameMoving<>(loc_application_A) >> bodycoordA;
        frame_Bw = ChFrameMoving<>(loc_application_B) >> bodycoordB;
        ChFrameMoving<> rel_AB = frame_Aw >> frame_Bw.GetInverse();

        double in[13];
        double out[78];
        for (int k = 0; k < 78; k++)
            out[k] = 0.0;
        Input(rel_AB, mbodyA->GetChTime(), in);
        if (law(ctx.get(), 3, in, out, 78) != 0) {
            ChLoadCustomMultiple::ComputeJacobian(state_x, state_w);
            return;
        }

        // Populate unperturbed wrench and load_Q (same convention as ChLoadBodyBody::ComputeQ)
        ChVector3d fA_Bw(out[0], out[1], out[2]);
        ChVector3d mA_Bw(out[3], out[4], out[5]);
        locB_force = -fA_Bw;
        locB_torque = -mA_Bw;

        ChVector3d abs_force = frame_Bw.TransformDirectionLocalToParent(locB_force);
        ChVector3d abs_torque = frame_Bw.TransformDirectionLocalToParent(locB_torque);
        ChVector3d F_A_abs = -abs_force;
        ChVector3d M_A_abs = -abs_torque;

        ChVector3d rA = frame_Aw.GetPos() - bodycoordA.GetPos();
        ChVector3d rB = frame_Bw.GetPos() - bodycoordB.GetPos();
        ChVector3d d = frame_Aw.GetPos() - frame_Bw.GetPos();
        ChVector3d rBd = rB + d;

        ChVector3d loc_ftorque = bodycoordA.GetRot().RotateBack(rA % F_A_abs);
        ChVector3d loc_torque = bodycoordA.GetRot().RotateBack(M_A_abs);
        load_Q.segment(0, 3) = F_A_abs.eigen();
        load_Q.segment(3, 3) = (loc_ftorque + loc_torque).eigen();

        loc_ftorque = bodycoordB.GetRot().RotateBack(rB % abs_force);
        loc_torque = bodycoordB.GetRot().RotateBack(abs_torque);
        load_Q.segment(6, 3) = abs_force.eigen();
        load_Q.segment(9, 3) = (loc_ftorque + loc_torque).eigen();

        auto to_mat3 = [](const ChMatrix33<>& m) -> Eigen::Matrix3d {
            Eigen::Matrix3d e;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    e(r, c) = m(r, c);
            return e;
        };
        auto skew = [](const ChVector3d& v) -> Eigen::Matrix3d {
            Eigen::Matrix3d s;
            s << 0.0, -v.z(), v.y(),
                 v.z(), 0.0, -v.x(),
                 -v.y(), v.x(), 0.0;
            return s;
        };

        Eigen::Matrix3d RA = to_mat3(bodycoordA.GetRotMat());
        Eigen::Matrix3d RB = to_mat3(bodycoordB.GetRotMat());
        Eigen::Matrix3d RBwT = to_mat3(frame_Bw.GetRotMat()).transpose();

        // Wrench-projection Jacobian J_Q (Q = J_Q^T * w_A^{Bw}) and kinematic Jacobian J_v (du_rel/dv = dq_rel/dq)
        Eigen::Matrix<double, 6, 12> J_Q = Eigen::Matrix<double, 6, 12>::Zero();
        J_Q.block<3, 3>(0, 0) = RBwT;
        J_Q.block<3, 3>(0, 3) = -RBwT * skew(rA) * RA;
        J_Q.block<3, 3>(0, 6) = -RBwT;
        J_Q.block<3, 3>(0, 9) = RBwT * skew(rB) * RB;
        J_Q.block<3, 3>(3, 3) = RBwT * RA;
        J_Q.block<3, 3>(3, 9) = -RBwT * RB;

        Eigen::Matrix<double, 6, 12> J_v = J_Q;
        J_v.block<3, 3>(0, 9) = RBwT * skew(rBd) * RB;

        // Velocity-from-pose perturbation J_vq = d(u_rel)/dq at fixed state_w
        ChVector3d wA_abs = bodycoordA.GetRot().Rotate(bodycoordA.GetAngVelLocal());
        ChVector3d wB_abs = bodycoordB.GetRot().Rotate(bodycoordB.GetAngVelLocal());
        ChVector3d u_abs = frame_Bw.TransformDirectionLocalToParent(rel_AB.GetPosDt());
        Eigen::Matrix3d swA = skew(wA_abs);
        Eigen::Matrix3d swB = skew(wB_abs);

        Eigen::Matrix<double, 6, 12> J_vq = Eigen::Matrix<double, 6, 12>::Zero();
        J_vq.block<3, 3>(0, 0) = -RBwT * swB;
        J_vq.block<3, 3>(0, 3) = RBwT * (-skew(Vcross(wA_abs, rA)) + swB * skew(rA)) * RA;
        J_vq.block<3, 3>(0, 6) = RBwT * swB;
        J_vq.block<3, 3>(0, 9) = RBwT * (skew(u_abs) - skew(rBd) * swB) * RB;
        J_vq.block<3, 3>(3, 3) = -RBwT * swA * RA;
        J_vq.block<3, 3>(3, 9) = RBwT * swA * RB;

        // Geometric stiffness K_geom = -d(J_Q^T * w_A^{Bw})/dq at fixed w_A^{Bw}
        ChVector3d rA_loc = loc_application_A.GetPos();
        ChVector3d F_A_locA = bodycoordA.GetRot().RotateBack(F_A_abs);
        ChVector3d M_A_locA = bodycoordA.GetRot().RotateBack(M_A_abs);
        Eigen::Matrix3d sF = skew(F_A_abs);
        Eigen::Matrix3d sM = skew(M_A_abs);

        Eigen::Matrix<double, 12, 12> K_geom = Eigen::Matrix<double, 12, 12>::Zero();
        K_geom.block<3, 3>(0, 9) = sF * RB;
        K_geom.block<3, 3>(3, 3) = -(skew(rA_loc) * skew(F_A_locA) + skew(M_A_locA));
        K_geom.block<3, 3>(3, 9) = RA.transpose() * (skew(rA) * sF + sM) * RB;
        K_geom.block<3, 3>(6, 9) = -sF * RB;

        Eigen::Matrix<double, 6, 6> K_loc, C_loc;
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                K_loc(i, j) = out[6 + i * 6 + j];
                C_loc(i, j) = out[42 + i * 6 + j];
            }
        }

        Eigen::Matrix<double, 12, 12> K12 = J_Q.transpose() * (K_loc * J_v + C_loc * J_vq) + K_geom;
        Eigen::Matrix<double, 12, 12> R12 = J_Q.transpose() * C_loc * J_v;

        m_jacobians->K = K12;
        m_jacobians->R = R12;
        m_jacobians->M.setZero();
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

extern "C" {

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
    std::shared_ptr<double> wear_backlash_ptr;
    ChQuaterniond qz = QuatZ(V(axis));
    // shaft axis given in body A's frame; the same physical direction in body B's frame (gears and pulleys)
    ChQuaterniond qzB = bb->GetRot().GetConjugate() * (ba->GetRot() * qz);
    switch (type) {
        case 0: {
            auto l = chrono_types::make_shared<ChLinkLockGear>();
            l->Initialize(ba, bb, ChFrame<>());
            // points of the two shafts (absolute) at p[5..11), else the body origins
            // (passing NaN in p[5] selects body origins while still allowing p[11..] compliance payload)
            const bool pts = (np >= 11) && !std::isnan(p[5]);
            // Optional bevel / intersecting second shaft axis in body B's local frame at p[29..32)
            if (np >= 32 && std::isfinite(p[29]) && V(p + 29).Length2() > 1e-12) {
                qzB = QuatZ(V(p + 29));
            }
            l->SetFrameShaft1(ChFrame<>(pts ? ba->TransformPointParentToLocal(V(p + 5)) : VNULL, qz));
            l->SetFrameShaft2(ChFrame<>(pts ? bb->TransformPointParentToLocal(V(p + 8)) : VNULL, qzB));
            const double ra = P(0, 1.0);
            const double rb = P(1, 1.0);
            const bool epicyclic = P(2) > 0.5;
            l->SetTransmissionRatio(ra / std::max(rb, 1e-12));
            l->SetEpicyclic(epicyclic);
            l->SetEnforcePhase(true);
            l->SetPhaseAutomatically();
            l->SetPressureAngle(P(3, 20.0) * CH_DEG_TO_RAD);
            l->SetPitchAngle(P(4, 0.0) * CH_DEG_TO_RAD);
            // Extended compliant / TVMS / microgeometry STE / backlash deadband payload (np >= 15):
            //   p[11]     compliant (> 0.5 enables ChLinkLockGear::SetTeethCompliant)
            //   p[12]     k_mean [N/m] normal mesh stiffness (default 1e8)
            //   p[13]     c_damp [N*s/m] normal mesh damping (default 1e3)
            //   p[14]     backlash_m [m] initial circumferential/normal backlash deadband (>= 0)
            // Optional TVMS + STE 3-harmonic Fourier series (np >= 29 && p[15] > 0.5 && p[16] >= 1.0):
            //   p[15]     has_tvms (> 0.5)
            //   p[16]     z1 pinion tooth count
            //   p[17..23] (ak[0], bk[0], ak[1], bk[1], ak[2], bk[2]) [N/m]
            //   p[23..29] (ae[0], be[0], ae[1], be[1], ae[2], be[2]) [rad] (STE phase error e(theta)/ra)
            if (np >= 15 && P(11) > 0.5) {
                const double k_mean = (P(12, 1e8) > 0.0) ? P(12, 1e8) : 1e8;
                const double c_damp = std::max(0.0, P(13, 1e3));
                const double base_backlash_m = std::max(0.0, P(14, 0.0));
                l->SetTeethCompliant(true, k_mean, c_damp);
                wear_backlash_ptr = std::make_shared<double>(0.0);
                const bool has_tvms = (np >= 29 && P(15) > 0.5 && P(16) >= 1.0);
                const double z1 = has_tvms ? P(16) : 0.0;
                const std::array<double, 3> ak = {has_tvms ? P(17) : 0.0, has_tvms ? P(19) : 0.0, has_tvms ? P(21) : 0.0};
                const std::array<double, 3> bk = {has_tvms ? P(18) : 0.0, has_tvms ? P(20) : 0.0, has_tvms ? P(22) : 0.0};
                const std::array<double, 3> ae = {has_tvms ? P(23) : 0.0, has_tvms ? P(25) : 0.0, has_tvms ? P(27) : 0.0};
                const std::array<double, 3> be = {has_tvms ? P(24) : 0.0, has_tvms ? P(26) : 0.0, has_tvms ? P(28) : 0.0};
                const double k_floor = 0.1 * k_mean;
                auto phase0_captured = std::make_shared<bool>(false);
                auto phase0 = std::make_shared<double>(0.0);
                auto backlash_was_active = std::make_shared<bool>(false);
                auto wear_ptr = wear_backlash_ptr;
                s->prestep.push_back([l, epicyclic, k_mean, k_floor, c_damp, has_tvms, z1, ak, bk, ae, be,
                                      base_backlash_m, wear_ptr, phase0_captured, phase0, backlash_was_active](double) {
                    const double r1 = std::abs(l->GetRadius1());
                    if (!*phase0_captured && r1 > 1e-12) {
                        *phase0 = l->GetPhase();
                        *phase0_captured = true;
                    }
                    double k_val = k_mean;
                    double err_rad = 0.0;
                    if (has_tvms) {
                        const double theta = l->GetRotation1();
                        for (int h = 0; h < 3; ++h) {
                            const double arg = (h + 1) * z1 * theta;
                            const double cs = std::cos(arg);
                            const double sn = std::sin(arg);
                            k_val += ak[h] * cs + bk[h] * sn;
                            err_rad += ae[h] * cs + be[h] * sn;
                        }
                        k_val = std::max(k_floor, k_val);
                    }
                    const double b = base_backlash_m + std::max(0.0, *wear_ptr);
                    if (b > 0.0 && *phase0_captured && r1 > 1e-12) {
                        *backlash_was_active = true;
                        const double realtau = epicyclic ? -l->GetTransmissionRatio() : l->GetTransmissionRatio();
                        if (std::abs(realtau) > 1e-12) {
                            double m_delta = -(l->GetRotation2() / realtau) - l->GetRotation1() - (*phase0 + err_rad);
                            m_delta = std::remainder(m_delta, CH_2PI);
                            const double disp = r1 * m_delta;
                            const double half_b = 0.5 * b;
                            if (disp > half_b) {
                                l->SetTeethStiffness(k_val);
                                l->SetTeethDamping(c_damp);
                                l->SetPhase(*phase0 + err_rad + half_b / r1);
                            } else if (disp < -half_b) {
                                l->SetTeethStiffness(k_val);
                                l->SetTeethDamping(c_damp);
                                l->SetPhase(*phase0 + err_rad - half_b / r1);
                            } else {
                                l->SetTeethStiffness(1e-6 * k_mean);
                                l->SetTeethDamping(0.0);
                                l->SetPhase(*phase0 + err_rad);
                            }
                            l->Update(l->GetChTime(), UpdateFlags::UPDATE_ALL);
                        }
                    } else if (b > 0.0 && !*phase0_captured) {
                        // Initial step starts at m_delta == 0 (center of backlash deadband).
                        *backlash_was_active = true;
                        l->SetTeethStiffness(1e-6 * k_mean);
                        l->SetTeethDamping(0.0);
                    } else if (has_tvms || *backlash_was_active) {
                        *backlash_was_active = false;
                        l->SetTeethStiffness(k_val);
                        l->SetTeethDamping(c_damp);
                        if (*phase0_captured) {
                            l->SetPhase(*phase0 + err_rad);
                            l->Update(l->GetChTime(), UpdateFlags::UPDATE_ALL);
                        }
                    }
                });
            }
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
    int id = s->AddItem(ItemKind::Coupling3d, type, obj);
    if (wear_backlash_ptr)
        s->items[id].backlash_m = wear_backlash_ptr;
    return id;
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
            const double ra = P(0, 0.05);
            const double rb = P(1, 0.1);
            const double k0 = P(3, 1e8);
            const double c0 = P(4, 1e3);
            auto c = chrono_types::make_shared<ChShaftsElasticGear>(sa, sb, k0, c0, ra, ra / std::max(rb, 1e-12));
            c->SetTransmissionRatioFromRadii(ra, rb, P(2) > 0.5);
            // Optional initial geometric backlash deadband [m] and tooth-pass time-varying mesh
            // stiffness k_m(theta) + static transmission error excitation e(theta)/ra [rad]:
            //   np == 5:  [ra, rb, internal, k, c] (base_backlash_m = 0, no TVMS)
            //   np == 6:  [ra, rb, internal, k, c, backlash_m] (no TVMS)
            //   np == 19: [..., z1, k_mean, ak0,bk0,ak1,bk1,ak2,bk2, ae0,be0,ae1,be1,ae2,be2] (base_backlash_m = 0)
            //   np >= 20: [..., (same 19), backlash_m]
            // Live wear backlash from omp_shaft_gear_backlash_set() adds onto base_backlash_m.
            auto backlash_ptr = std::make_shared<double>(0.0);
            const bool has_tvms = (np >= 19 && P(5) >= 1.0 && P(6) > 0.0);
            const double base_backlash_m =
                (np >= 20) ? std::max(0.0, P(19, 0.0)) : ((np >= 6 && np < 19) ? std::max(0.0, P(5, 0.0)) : 0.0);
            const double z1 = has_tvms ? P(5) : 0.0;
            const double k_mean = has_tvms ? P(6) : k0;
            const std::array<double, 3> ak = {has_tvms ? P(7) : 0.0, has_tvms ? P(9) : 0.0, has_tvms ? P(11) : 0.0};
            const std::array<double, 3> bk = {has_tvms ? P(8) : 0.0, has_tvms ? P(10) : 0.0, has_tvms ? P(12) : 0.0};
            const std::array<double, 3> ae = {has_tvms ? P(13) : 0.0, has_tvms ? P(15) : 0.0, has_tvms ? P(17) : 0.0};
            const std::array<double, 3> be = {has_tvms ? P(14) : 0.0, has_tvms ? P(16) : 0.0, has_tvms ? P(18) : 0.0};
            const double k_floor = 0.1 * k_mean;
            const double ratio_el = c->GetTransmissionRatio();
            auto backlash_was_active = std::make_shared<bool>(false);
            s->prestep.push_back([c, sa, sb, ra, ratio_el, has_tvms, z1, k_mean, k_floor, c0, ak, bk, ae, be,
                                  base_backlash_m, backlash_ptr, backlash_was_active](double) {
                double k_val = k_mean;
                double err_rad = 0.0;
                if (has_tvms) {
                    const double theta = sa->GetPos();
                    for (int h = 0; h < 3; ++h) {
                        const double arg = (h + 1) * z1 * theta;
                        const double cs = std::cos(arg);
                        const double sn = std::sin(arg);
                        k_val += ak[h] * cs + bk[h] * sn;
                        err_rad += ae[h] * cs + be[h] * sn;
                    }
                    k_val = std::max(k_floor, k_val);
                }
                const double b = base_backlash_m + std::max(0.0, *backlash_ptr);
                if (b > 0.0 && std::abs(ratio_el) > 1e-12 && ra > 0.0) {
                    *backlash_was_active = true;
                    const double rel = ra * (sa->GetPos() - err_rad) - (ra / ratio_el) * sb->GetPos();
                    const double half_b = 0.5 * b;
                    if (rel > half_b) {
                        c->SetTeethStiffness(k_val);
                        c->SetTeethDamping(c0);
                        c->SetRestPhase(err_rad + half_b / ra);
                    } else if (rel < -half_b) {
                        c->SetTeethStiffness(k_val);
                        c->SetTeethDamping(c0);
                        c->SetRestPhase(err_rad - half_b / ra);
                    } else {
                        c->SetTeethStiffness(1e-6 * k_mean);
                        c->SetTeethDamping(0.0);
                        c->SetRestPhase(err_rad);
                    }
                } else if (has_tvms || *backlash_was_active) {
                    *backlash_was_active = false;
                    c->SetTeethStiffness(k_val);
                    c->SetTeethDamping(c0);
                    c->SetRestPhase(err_rad);
                }
            });
            s->Loads()->Add(c);
            int id = s->AddItem(ItemKind::ShaftCouple, 9, nullptr);
            s->items[id].load = c;
            s->items[id].sa = sa;
            s->items[id].sb = sb;
            s->items[id].backlash_m = backlash_ptr;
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
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (item < 0 || item >= (int)s->items.size())
            return;
        if (auto c = std::dynamic_pointer_cast<ChShaftsAppliedTorque>(s->items[item].obj))
            c->SetTorque(torque);
    });
}

void omp_shaft_gear_backlash_set(OmpSys* s, int item, double delta_m) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (item < 0 || item >= (int)s->items.size())
            return;
        if (s->items[item].backlash_m)
            *s->items[item].backlash_m = std::max(0.0, delta_m);
    });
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
                    auto F1 = l->GetFrame1Abs();
                    auto F = l->GetFrame2Abs();
                    auto f = F.TransformDirectionLocalToParent(w.force);
                    auto t = F.TransformDirectionLocalToParent(w.torque);
                    const bool use_frame1 = (it.subtype == 30 || (it.kind == ItemKind::NodeLink && it.subtype == 2));
                    if (use_frame1) {
                        // supports (frames and partial supports of FE nodes): the wrench on the supported part
                        // (body / node, link frame 1)
                        auto w1 = l->GetReaction1();
                        f = F1.TransformDirectionLocalToParent(w1.force);
                        t = F1.TransformDirectionLocalToParent(w1.torque);
                    }
                    if (auto lm = std::dynamic_pointer_cast<ChLinkMarkers>(it.obj); lm && !lm->IsDisabled()) {
                        // ChLinkLock / ChLinkMarkers keep internal actuator, spring/damper, clearance, and
                        // step-locked ChLinkLockBrake loads in C_force / C_torque (expressed in Frame2 orientation,
                        // applied at Frame1 origin) separately from constraint GetReaction1()/GetReaction2().
                        const ChVector3d f_int = F.TransformDirectionLocalToParent(lm->GetAccumulatedForce());
                        const ChVector3d t_int = F.TransformDirectionLocalToParent(lm->GetAccumulatedTorque());
                        if (use_frame1) {
                            f += f_int;
                            t += t_int;
                        } else {
                            f -= f_int;
                            t -= t_int + (F1.GetPos() - F.GetPos()).Cross(f_int);
                        }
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
                    // ChLinkLockGear extras appended after standard indices 0..13:
                    //   14: tooth normal contact force [N] (GetContactForce)
                    //   15: active normal mesh stiffness [N/m] (0 when rigid)
                    if (auto g = std::dynamic_pointer_cast<ChLinkLockGear>(it.obj)) {
                        v.push_back(g->GetContactForce());
                        v.push_back(g->IsTeethCompliant() ? g->GetTeethStiffness() : 0.0);
                    }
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
                        const double f = c->GetContactForce();
                        const double ra = c->GetGearRadius1();
                        const double ratio = c->GetTransmissionRatio();
                        // Generalized torques applied to shafts A and B matching ChShaftsElasticGear::ComputeQ:
                        //   load_Q(0) = +Ra * f
                        //   load_Q(1) = -(Ra / ratio) * f  (= +Rb * f external, -Rb * f internal)
                        const double torque_a = ra * f;
                        const double torque_b = (std::abs(ratio) > 1e-12) ? -(ra / ratio) * f : 0.0;
                        v = {f, torque_a, torque_b, c->GetTeethStiffness()};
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

}  // extern "C"
