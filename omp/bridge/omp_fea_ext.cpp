// =============================================================================
// omp_fea_ext — FE solid extensions of the omp_chrono bridge:
//   1. Materials of the multiphysics deformation parts (ChFEModelDeformation /
//      ChFEModelThermoDeformation): J2 elastoplasticity
//      (ChMaterial3DStressPlasticJ2, isotropic linear + Voce and kinematic
//      hardening), Mooney-Rivlin and Ogden hyperelasticity
//      (ChMaterial3DStressOgden); equivalent plastic strain read-out.
//   2. Distributing (RBE3) coupling of translational FE nodes to a body
//      (ChLinkNodeSetFrame) and rigid (RBE2) coupling of FE nodes to a body
//      (ChLinkNodeSetFrameRigid).
//   3. Bolt pretension section: two RBE3 references on the two faces of a cut,
//      a ChLinkMotorLinearForce that applies the preload, then a
//      ChLinkMotorLinearPosition that locks the reached length.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "chrono/fea/ChLinkNodeSetFrame.h"
#include "chrono/fea/ChLinkNodeSetFrameRigid.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChLoaderHeatMovingSource.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalStress.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressOgden.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/functions/ChFunctionConst.h"
#include "chrono/physics/ChLinkMotorLinearForce.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"

using namespace omp;

static MpSolid& MpPart(OmpSys* s, int id) {
    if (id < 0 || id >= (int)s->mp.size())
        throw std::runtime_error("invalid multiphysics part id");
    return s->mp[id];
}

// ---------------------------------------------------------------------------- 1. materials

int omp_mp_material_set(OmpSys* s, int solid, int kind, const double* p, int np) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    std::shared_ptr<ChMaterial3DStress> mat;
    double rho = 0;
    if (kind == 0) {
        // J2: p = [rho, E, nu, sigma_y, H_iso, sigma_inf, delta, H_kin]
        if (np < 8)
            throw std::runtime_error("J2 plasticity needs 8 parameters");
        if (!(p[3] > 0))
            throw std::runtime_error("J2 plasticity: the yield stress must be positive");
        auto m = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(p[1], p[2], p[3]);
        m->SetIsotropicHardeningModulus(p[4]);
        // sigma_inf <= sigma_y or delta <= 0: no Voce term
        if (p[5] > p[3] && p[6] > 0)
            m->SetSaturationHardening(p[5], p[6]);
        m->SetKinematicHardeningModulus(p[7]);
        rho = p[0];
        mat = m;
    } else if (kind == 1) {
        // Mooney-Rivlin: p = [rho, C10, C01, kappa]
        if (np < 4)
            throw std::runtime_error("Mooney-Rivlin needs 4 parameters");
        if (!(p[1] + p[2] > 0) || !(p[3] > 0))
            throw std::runtime_error("Mooney-Rivlin: C10 + C01 and the bulk modulus must be positive");
        auto m = chrono_types::make_shared<ChMaterial3DStressOgden>();
        m->SetAsMooneyRivlin(p[1], p[2], p[3]);
        rho = p[0];
        mat = m;
    } else if (kind == 2) {
        // Ogden: p = [rho, kappa, mu_1, alpha_1, mu_2, alpha_2, ...] (W = sum mu_i / alpha_i (sum_j lambda_j^alpha_i - 3))
        if (np < 4 || (np - 2) % 2 != 0)
            throw std::runtime_error("Ogden needs rho, kappa and pairs (mu, alpha)");
        auto m = chrono_types::make_shared<ChMaterial3DStressOgden>();
        m->CoefficientsMu().clear();
        m->CoefficientsAlpha().clear();
        for (int i = 2; i + 1 < np; i += 2) {
            if (!(p[i] * p[i + 1] > 0))
                throw std::runtime_error("Ogden: every pair needs mu * alpha > 0");
            m->CoefficientsMu().push_back(p[i]);
            m->CoefficientsAlpha().push_back(p[i + 1]);
        }
        m->SetKappa(p[1]);
        rho = p[0];
        mat = m;
    } else {
        throw std::runtime_error("unknown solid material kind");
    }
    mat->SetDensity(rho);
    // The per-point data of the material (plastic state) is allocated when the model is set up: replace the material
    // before the first step
    if (auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model)) {
        if (kind != 0)
            throw std::runtime_error("thermo-elastic parts support the J2 plastic material only");
        td->material_thermalstress->material_stress = mat;
        td->material_thermalstress->SetDensity(rho);
    } else if (auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model)) {
        d->material = mat;
    } else {
        throw std::runtime_error("this multiphysics part has no deformation field");
    }
    if (kind == 0)
        s->has_plasticity = true;
    else if (kind == 1 || kind == 2)
        ms.hyperelastic = true;
    return 0;
    OMP_CATCH(-1)
}

// Mean equivalent plastic strain of the material points of each element (committed at the end of the last step);
// 0 for elastic materials. Returns the number of elements written.
int omp_mp_plastic_strain(OmpSys* s, int solid, double* out, int max) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    int n = std::min((int)ms.elems.size(), max);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    auto d = std::dynamic_pointer_cast<ChFEModelDeformation>(ms.model);
    for (int e = 0; e < n; e++) {
        out[e] = 0;
        std::vector<std::unique_ptr<ChFieldData>>* pts = nullptr;
        if (d)
            pts = &d->ElementData(ms.elems[e]).matpoints_data;
        else if (td)
            pts = &td->ElementData(ms.elems[e]).matpoints_data;
        if (!pts || pts->empty())
            continue;
        double sum = 0;
        for (auto& pt : *pts)
            if (auto pd = dynamic_cast<ChFieldDataPlasticJ2*>(pt.get()))
                sum += pd->GetAccumulatedPlasticStrain();
        out[e] = sum / pts->size();
    }
    return n;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 2. RBE3

static std::vector<std::shared_ptr<ChNodeFEAxyz>> XyzNodes(OmpSys* s, const int* nodes, int n) {
    std::vector<std::shared_ptr<ChNodeFEAxyz>> list;
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in a distributing coupling");
        auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[nodes[i]]);
        if (!nx)
            throw std::runtime_error(
                "a distributing (RBE3) coupling needs translational nodes (solid parts with corotational / ANCF elements, "
                "or the corner nodes of a shell or beam mesh without rotations)");
        list.push_back(nx);
    }
    return list;
}

// Distributing coupling of the nodes to the body (reference); weights null: equal weights.
// Item: NodeLink subtype 3, read-out = reaction on the reference (force, torque, absolute).
int omp_rbe3_add(OmpSys* s, const int* nodes, int n, const double* weights, int body) {
    OMP_TRY
    auto list = XyzNodes(s, nodes, n);
    std::vector<double> w;
    if (weights)
        w.assign(weights, weights + n);
    auto b = s->Body(body);
    auto l = chrono_types::make_shared<ChLinkNodeSetFrame>();
    l->Initialize(list, b, w);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 3, l);
    OMP_CATCH(-1)
}

// Rigid coupling of the nodes to the body (reference): the nodes follow the body as points of it. Translational nodes
// (ChNodeFEAxyz and derived) are tied in position, nodes with rotations (ChNodeFEAxyzrot) in position and rotation.
// mask: 6 flags x, y, z, rx, ry, rz in the body axes (nonzero = constrained, Nastran CM 123456), null = all; the
// rotational flags apply to nodes with rotations only.
// Item: NodeLink subtype 3, read-out = reaction on the reference (force, torque about the body origin, absolute).
int omp_rbe2_add(OmpSys* s, const int* nodes, int n, const int* mask, int body) {
    OMP_TRY
    std::vector<std::shared_ptr<ChNodeFEAxyz>> list;
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> list_rot;
    for (int i = 0; i < n; i++) {
        if (nodes[i] < 0 || nodes[i] >= (int)s->nodes.size())
            throw std::runtime_error("invalid node id in a rigid coupling");
        if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(s->nodes[nodes[i]]))
            list.push_back(nx);
        else if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(s->nodes[nodes[i]]))
            list_rot.push_back(nr);
        else
            throw std::runtime_error("a rigid (RBE2) coupling needs FE nodes with positions (solid, shell or beam meshes)");
    }
    auto b = s->Body(body);
    auto l = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    if (mask)
        l->SetConstrainedCoords(mask[0] != 0, mask[1] != 0, mask[2] != 0, mask[3] != 0, mask[4] != 0, mask[5] != 0);
    l->Initialize(list, list_rot, b);
    s->sys.Add(l);
    return s->AddItem(ItemKind::NodeLink, 3, l);
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 3. bolt pretension

// Pretension section between two node sets (the faces of a cut through a bolt shank, side A towards -axis, side B
// towards +axis). Each face is coupled by RBE3 to a light reference body at its centroid. Until t_lock, a force motor
// pulls the faces together with the force `force` * fn(t) (fn < 0: constant); at t_lock the reached length is locked by a
// position motor, which then carries the bolt force (joint diagram: F_bolt = F_pre + phi F_ext until separation).
// Item: MotorLin subtype 10, read-out [gap change, rate, bolt force (tension > 0), power, acceleration].
int omp_bolt_pretension_add(OmpSys* s, const int* nodes_a, int na, const int* nodes_b, int nb, const double axis[3],
                            double force, int fn, double t_lock, double ref_mass) {
    OMP_TRY
    ChVector3d z = ChVector3d(axis[0], axis[1], axis[2]);
    if (z.Length() == 0)
        throw std::runtime_error("bolt pretension: zero axis");
    z.Normalize();
    auto la = XyzNodes(s, nodes_a, na);
    auto lb = XyzNodes(s, nodes_b, nb);
    auto centroid = [](const std::vector<std::shared_ptr<ChNodeFEAxyz>>& l) {
        ChVector3d c = VNULL;
        for (auto& nd : l)
            c += nd->GetPos() / (double)l.size();
        return c;
    };
    ChVector3d ca = centroid(la), cb = centroid(lb);
    double m = ref_mass > 0 ? ref_mass : 1e-3;
    auto ref = [&](const ChVector3d& c) {
        auto b = chrono_types::make_shared<ChBody>();
        b->SetPos(c);
        b->SetMass(m);
        b->SetInertiaXX(ChVector3d(m * 1e-4, m * 1e-4, m * 1e-4));
        s->AddBody(b);
        return b;
    };
    auto ba = ref(ca), bb = ref(cb);
    for (auto [l, b] : {std::make_pair(la, ba), std::make_pair(lb, bb)}) {
        auto c = chrono_types::make_shared<ChLinkNodeSetFrame>();
        c->Initialize(l, b);
        s->sys.Add(c);
        s->AddItem(ItemKind::NodeLink, 3, c);
    }

    // Motor frame at the midpoint, Z = axis. The motor coordinate is the Z offset of body 1 (side A) relative to
    // body 2 (side B); a positive motor force acts on body 1 along +Z, i.e. pulls side A towards side B (bolt tension).
    ChFrame<> frame(0.5 * (ca + cb), QuatFromVec2Vec(VECT_Z, z));
    auto fmot = chrono_types::make_shared<ChLinkMotorLinearForce>();
    fmot->SetGuideConstraint(ChLinkMotorLinear::GuideConstraint::PRISMATIC);
    fmot->Initialize(ba, bb, frame);
    auto fpre = fn >= 0 ? s->Fn(fn) : std::shared_ptr<ChFunction>(chrono_types::make_shared<ChFunctionConst>(1.0));
    auto scaled = chrono_types::make_shared<ChFunctionConst>(0.0);
    fmot->SetMotorFunction(scaled);
    s->sys.Add(fmot);

    auto lock = chrono_types::make_shared<ChLinkMotorLinearPosition>();
    lock->SetGuideConstraint(ChLinkMotorLinear::GuideConstraint::PRISMATIC);
    lock->Initialize(ba, bb, frame);
    auto hold = chrono_types::make_shared<ChFunctionConst>(0.0);
    lock->SetMotorFunction(hold);
    lock->SetDisabled(true);
    s->sys.Add(lock);

    int id = s->AddItem(ItemKind::MotorLin, 10, fmot);
    s->items[id].fn = fpre;
    bool locked = false;
    s->prestep.push_back([s, id, fmot, lock, hold, scaled, fpre, force, t_lock, locked](double t) mutable {
        if (!locked && t >= t_lock) {
            // lock the reached length of the section: the position motor takes over the bolt force
            hold->SetConstant(fmot->GetMotorPos());
            fmot->SetDisabled(true);
            lock->SetDisabled(false);
            s->items[id].obj = lock;
            locked = true;
        }
        if (!locked)
            scaled->SetConstant(force * fpre->GetVal(t));
    });
    return id;
    OMP_CATCH(-1)
}

// ---------------------------------------------------------------------------- 4. moving 3D heat source & alpha(T)

int omp_mp_moving_heat_source_add(OmpSys* s, int solid, const int* elems, int ne, int kind, const double* params,
                                  int np, const double* waypoints, int n_wp, int int_pts) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    if (!ms.tf)
        throw std::runtime_error("moving heat source requires a temperature field");
    auto lc = s->Loads();

    std::vector<ChLoaderHeatMovingSource::Waypoint> path;
    if (waypoints && n_wp > 0) {
        path.reserve(n_wp);
        for (int k = 0; k < n_wp; ++k) {
            const double* w = waypoints + 8 * k;
            path.push_back({w[0], ChVector3d(w[1], w[2], w[3]), ChVector3d(w[4], w[5], w[6]), w[7]});
        }
    }

    auto loaders = std::make_shared<std::vector<std::shared_ptr<ChLoaderHeatMovingSource>>>();
    for (int i = 0; i < ne; ++i) {
        int ei = elems ? elems[i] : i;
        if (ei < 0 || ei >= (int)ms.elems.size())
            continue;
        auto vol = std::dynamic_pointer_cast<ChFieldElementVolume>(ms.elems[ei]);
        if (!vol)
            continue;
        auto lv = chrono_types::make_shared<ChFieldElementLoadableVolume>(vol, ms.tf);
        auto l = chrono_types::make_shared<ChLoaderHeatMovingSource>(lv, vol, ms.tf, ms.df);
        if (kind == 0) {
            if (np < 7)
                throw std::runtime_error("Goldak heat source needs at least 7 parameters");
            l->SetGoldak(params[0], params[1], params[2], params[3], params[4], params[5], params[6],
                         np > 7 ? (params[7] > 0.5) : true);
        } else if (kind == 1) {
            if (np < 3)
                throw std::runtime_error("Gaussian heat source needs at least 3 parameters");
            l->SetGaussian(params[0], params[1], params[2], np > 3 ? (params[3] > 0.5) : true);
        } else {
            throw std::runtime_error("unknown moving heat source kind");
        }
        if (int_pts >= 1)
            l->SetIntegrationPoints(int_pts);
        if (!path.empty())
            l->SetPath(path);
        lc->Add(l);
        loaders->push_back(l);
    }

    s->prestep.push_back([loaders](double t) {
        for (auto& l : *loaders)
            l->SetTime(t);
    });
    return 0;
    OMP_CATCH(-1)
}

int omp_mp_set_alpha_table(OmpSys* s, int solid, const double* temps, const double* alphas, int n, int mode,
                           double secant_ref_temp) {
    OMP_TRY
    auto& ms = MpPart(s, solid);
    auto td = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(ms.model);
    if (!td || !td->material_thermalstress)
        throw std::runtime_error("alpha table requires a ChFEModelThermoDeformation part");
    std::vector<double> tv(temps, temps + n), av(alphas, alphas + n);
    if (mode == 1)
        td->material_thermalstress->SetSecantAlphaTable(tv, av, secant_ref_temp);
    else
        td->material_thermalstress->SetAlphaTable(tv, av);
    return 0;
    OMP_CATCH(-1)
}
