// Chrono::Peridynamics: meshless solids / liquids made of ChNodePeri particles bonded within a
// horizon (bond-based, implicit bond-based, linear-elastic state-based, springs, liquid).
#include "omp_internal.h"

#include "chrono_peridynamics/ChPeridynamics.h"
#include "chrono_peridynamics/ChMatterPeriBB.h"
#include "chrono_peridynamics/ChMatterPeriBBimplicit.h"
#include "chrono_peridynamics/ChMatterPeriLinearElastic.h"
#include "chrono_peridynamics/ChMatterPeriLiquid.h"
#include "chrono_peridynamics/ChMatterPeriSprings.h"
#include "chrono/physics/ChContactMaterialSMC.h"

using namespace chrono;
using namespace chrono::peridynamics;

namespace {
template <class T>
int CountBroken(std::shared_ptr<ChMatterPeriBase> m, int& total) {
    auto t = std::dynamic_pointer_cast<T>(m);
    if (!t)
        return -1;
    int b = 0;
    for (auto& kv : t->GetMapOfBonds())
        b += kv.second.broken ? 1 : 0;
    total = (int)t->GetMapOfBonds().size();
    return b;
}
}  // namespace

void PeriSetup(OmpSys* s) {
    if (s->peri_bonded || s->peris.empty())
        return;
    s->peri_bonded = true;
    for (auto& p : s->peris)
        ChPeridynamics::SetupInitialBonds(&s->sys, p.peri);
}

extern "C" {

int omp_peri_add(OmpSys* s, int material, const double* mp, int nmp, int shape, const double size[3], const double pos[3],
                 const double quat[4], double spacing, double density, double horizon, double collision, const double fix_lo[3],
                 const double fix_hi[3], int fix, const double vel[3], double friction, double young, int gravity) {
    OMP_TRY
    auto P = [&](int i, double d = 0.0) { return i < nmp ? mp[i] : d; };
    // smooth (SMC) contact material for the boundary particles
    auto mat = s->Mat(friction, 0.1, young);
    std::shared_ptr<ChMatterPeriBase> m;
    switch (material) {
        case 1: {
            auto t = chrono_types::make_shared<ChMatterPeriBBimplicit>();
            t->SetYoungModulus(P(0, 1e7));
            t->damping = P(1, 0.001);
            if (P(2) > 0) {
                t->max_stretch_fracture = P(2);
                t->max_stretch_break = P(2) * 2.0;
            }
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
        case 2: {
            auto t = chrono_types::make_shared<ChMatterPeriLinearElastic>();
            t->SetYoungModulusPoisson(P(0, 1e7), P(3, 0.25));
            t->r_bulk = P(1, 0.0);
            if (P(2) > 0)
                t->max_stretch = P(2);
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
        case 3: {
            auto t = chrono_types::make_shared<ChMatterPeriSprings>();
            t->k = P(4, 100);
            t->r = P(5, 10);
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
        case 4: {
            auto t = chrono_types::make_shared<ChMatterPeriSpringsBreakable>();
            t->k = P(4, 100);
            t->r = P(5, 10);
            t->max_stretch = P(2, 0.08) > 0 ? P(2, 0.08) : 0.08;
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
        case 5: {
            auto t = chrono_types::make_shared<ChMatterPeriLiquid>();
            t->viscosity = P(6, 0.01);
            t->pressure_stiffness = P(7, 100);
            t->density = density;
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
        default: {
            auto t = chrono_types::make_shared<ChMatterPeriBB>();
            t->SetYoungModulus(P(0, 1e7));
            t->damping = P(1, 0.001);
            if (P(2) > 0)
                t->max_stretch = P(2);
            t->SetContactMaterial(mat);
            m = t;
            break;
        }
    }

    auto peri = chrono_types::make_shared<ChPeridynamics>();
    peri->AddMatter(m);
    ChCoordsys<> cs(ChVector3d(pos[0], pos[1], pos[2]), ChQuaterniond(quat[0], quat[1], quat[2], quat[3]));
    if (shape == 1)
        peri->FillSphere(m, size[0], spacing, density, cs, horizon, collision);
    else
        peri->FillBox(m, ChVector3d(size[0], size[1], size[2]), spacing, density, cs, horizon, collision);
    for (const auto& node : peri->GetNodes()) {
        auto p = node->GetPos();
        bool in = p.x() >= fix_lo[0] && p.x() <= fix_hi[0] && p.y() >= fix_lo[1] && p.y() <= fix_hi[1] && p.z() >= fix_lo[2] &&
                  p.z() <= fix_hi[2];
        if (fix && in)
            node->SetFixed(true);
        else
            node->SetPosDt(ChVector3d(vel[0], vel[1], vel[2]));
        // ChPeridynamics always adds the system gravity to its nodes: cancel it with the node force
        if (!gravity)
            node->SetForce(-node->GetMass() * s->sys.GetGravitationalAcceleration());
    }
    s->sys.Add(peri);
    s->peris.push_back({peri, m});
    return (int)s->peris.size() - 1;
    OMP_CATCH(-1)
}

int omp_peri_nodes(OmpSys* s, int peri, double* out, int max) {
    if (peri < 0 || peri >= (int)s->peris.size())
        return 0;
    auto& nodes = s->peris[peri].peri->GetNodes();
    int n = std::min((int)nodes.size(), max);
    if (out)
        for (int i = 0; i < n; i++) {
            auto p = nodes[i]->GetPos();
            out[3 * i] = p.x();
            out[3 * i + 1] = p.y();
            out[3 * i + 2] = p.z();
        }
    return (int)nodes.size();
}

// out: number of nodes, number of bonds, number of broken bonds (-1 if not tracked),
//      mean node speed, max node speed
int omp_peri_get(OmpSys* s, int peri, double out[5]) {
    if (peri < 0 || peri >= (int)s->peris.size())
        return 0;
    auto& pr = s->peris[peri];
    auto& nodes = pr.peri->GetNodes();
    int total = 0;
    int broken = CountBroken<ChMatterPeriBB>(pr.matter, total);
    if (broken < 0)
        broken = CountBroken<ChMatterPeriLinearElastic>(pr.matter, total);
    if (broken < 0)
        broken = CountBroken<ChMatterPeriSpringsBreakable>(pr.matter, total);
    if (broken < 0) {
        if (auto t = std::dynamic_pointer_cast<ChMatterPeriBBimplicit>(pr.matter)) {
            broken = 0;
            for (auto& kv : t->GetMapOfBonds())
                broken += kv.second.state != ChMatterDataPerBondBBimplicit::bond_state::ACTIVE ? 1 : 0;
            total = (int)t->GetMapOfBonds().size();
        } else if (auto t = std::dynamic_pointer_cast<ChMatterPeriSprings>(pr.matter)) {
            total = (int)t->GetNbonds();
        } else if (auto t = std::dynamic_pointer_cast<ChMatterPeriLiquid>(pr.matter)) {
            total = (int)t->GetNbonds();
        }
    }
    // broken bonds may be deleted once their particles separate: count the bonds lost since
    // the initial bonding plus those still flagged as broken
    if (s->peri_bonded && pr.bonds0 < 0)
        pr.bonds0 = total;
    if (pr.bonds0 > 0 && broken >= 0)
        broken += std::max(0, pr.bonds0 - total);
    if (pr.bonds0 > 0)
        total = pr.bonds0;
    double vs = 0, vmax = 0;
    for (auto& n : nodes) {
        double v = n->GetPosDt().Length();
        vs += v;
        vmax = std::max(vmax, v);
    }
    out[0] = (double)nodes.size();
    out[1] = total;
    out[2] = broken;
    out[3] = nodes.empty() ? 0 : vs / nodes.size();
    out[4] = vmax;
    return 1;
}
}
