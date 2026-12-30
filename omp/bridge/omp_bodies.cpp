// =============================================================================
// omp_bodies — rigid bodies, collision shapes/envelopes, heightfields,
// contacts, energy, conveyors, feeders, and particle clouds.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "chrono/assets/ChVisualShapeCapsule.h"
#include "chrono/assets/ChVisualShapeCone.h"
#include "chrono/collision/ChCollisionShapeCapsule.h"
#include "chrono/collision/ChCollisionShapeCone.h"
#include "chrono/collision/ChCollisionShapeSphere.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChConveyor.h"
#include "chrono/physics/ChFeeder.h"
#include "chrono/physics/ChLinkRSDA.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChParticleCloud.h"
#ifdef OMP_HAVE_MULTICORE
#include "chrono_multicore/physics/ChSystemMulticore.h"
#endif

using namespace chrono;
using namespace chrono::fea;
using namespace omp;

namespace omp {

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
// Applies `s`'s per-system collision margin and envelope to a collision model before its shapes are populated
// into Bullet (overriding Chrono's process-global defaults so concurrent OmpSys instances never interfere).
// When the user has not set an explicit margin (> 0) and `hmin > 0`, the margin is clamped to
// min(default_margin, max(0.02 * hmin, 1e-4)). With NSC contact and no explicit envelope (> 0) and `hmin > 0`,
// the envelope is clamped to min(default_envelope, max(0.5 * hmin, 1e-3)).
void ApplyCollisionModel(const OmpSys* s, ChCollisionModel* cm, double hmin) {
    if (!s || s->multicore || !cm)
        return;
    double margin = s->default_margin;
    if (!s->user_margin && hmin > 0.0)
        margin = std::min(margin, std::max(0.02 * hmin, 1e-4));
    double envelope = s->default_envelope;
    if (s->nsc && !s->user_envelope && hmin > 0.0)
        envelope = std::min(envelope, std::max(0.5 * hmin, 1e-3));
    cm->SetSafeMargin(static_cast<float>(margin));
    cm->SetEnvelope(static_cast<float>(envelope));
}

void AutoCollisionSize(OmpSys* s, ChBody& b, double hmin) {
    if (!s || s->multicore)
        return;
    auto cm = b.GetCollisionModel();
    if (!cm)
        return;
    ApplyCollisionModel(s, cm.get(), hmin);
}

}  // namespace omp

extern "C" {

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
            if (!col && (!path || !*path)) {
                // Visual-only mesh body with explicit mass/COM/inertia supplied by the caller:
                // skip Wavefront OBJ parsing while keeping ChBodyAuxRef so omp_body_set_com works.
                b = chrono_types::make_shared<ChBodyAuxRef>();
                b->SetMass(1.0);
                b->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
                break;
            }
            auto tm = ChTriangleMeshConnected::CreateFromWavefrontFile(path ? path : "", true, true);
            if (!tm)
                throw std::runtime_error(std::string("cannot read OBJ file ") + (path ? path : ""));
            if (dims[0] > 0 && dims[0] != 1.0)
                tm->Transform(VNULL, ChMatrix33<>(dims[0]));
            hmin = 0.5 * BoxExtentMin(tm->GetCoordsVertices());
            const double swept_r = (dims[1] > 0.0) ? dims[1] : ((dims[1] < 0.0) ? 0.0 : 0.002);
            b = chrono_types::make_shared<ChBodyEasyMesh>(tm, rho, true, true, col, mat, swept_r);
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
    if (!out)
        return;
    for (int k = 0; k < 4; k++)
        out[k] = 0;
    if (!s)
        return;
    omp_guarded(s, [&]() {
        auto b = s->Body(body);
        auto cm = b->GetCollisionModel();
        if (!cm)
            return;
        out[0] = cm->GetEnvelope();
        out[1] = cm->GetSafeMargin();
        out[2] = cm->GetNumShapes();
        out[3] = b->IsCollisionEnabled() ? 1.0 : 0.0;
    });
}

void omp_set_collision_split(OmpSys* s, int boxes) {
    if (!s)
        return;
    s->split_boxes = boxes != 0;
}

static void FillBodyState(OmpSys* s, int body, double out[16]) {
    auto b = s->Body(body);
    ChVector3d p, v, a;
    ChQuaterniond q;
    const auto w = b->GetAngVelParent();
    if (body >= 0 && s->BodyIsAuxRef(body)) {
        const auto* ar = static_cast<const ChBodyAuxRef*>(b.get());
        const auto& ref = ar->GetFrameRefToAbs();
        p = ref.GetPos();
        q = ref.GetRot();
        // velocity and acceleration of the reference point (the reported position), not of the COM
        v = ref.GetPosDt();
        a = ref.GetPosDt2();
    } else {
        p = b->GetPos();
        q = b->GetRot();
        v = b->GetPosDt();
        a = b->GetPosDt2();
    }
    out[0] = p.x();
    out[1] = p.y();
    out[2] = p.z();
    out[3] = q.e0();
    out[4] = q.e1();
    out[5] = q.e2();
    out[6] = q.e3();
    out[7] = v.x();
    out[8] = v.y();
    out[9] = v.z();
    out[10] = w.x();
    out[11] = w.y();
    out[12] = w.z();
    out[13] = a.x();
    out[14] = a.y();
    out[15] = a.z();
}

void omp_body_get(OmpSys* s, int body, double out[16]) {
    if (!out)
        return;
    std::fill(out, out + 16, 0.0);
    if (!s)
        return;
    omp_guarded(s, [&]() { FillBodyState(s, body, out); });
}

int omp_bodies_get_batch(OmpSys* s, const int* ids, int count, double* out16) {
    if (!s || count < 0 || (count > 0 && (!ids || !out16)))
        return -1;
    if (count == 0)
        return 0;
    return omp_guarded(s, -1, [&]() -> int {
        if (s->body_is_aux_ref.size() < s->bodies.size())
            s->SyncBodyFlags();
        for (int i = 0; i < count; ++i)
            FillBodyState(s, ids[i], out16 + static_cast<size_t>(i) * 16);
        return 0;
    });
}

int omp_num_contacts(OmpSys* s) {
    if (!s)
        return 0;
    return omp_guarded(s, 0, [&]() -> int { return static_cast<int>(s->sys.GetNumContacts()); });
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

}  // extern "C"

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

extern "C" {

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
    if (!out)
        return;
    std::fill(out, out + 4, 0.0);
    if (!s)
        return;
    omp_guarded(s, [&]() {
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
    });
}

}  // extern "C"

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

// Tangential friction force statistics and sliding-contact detection (|Ft| >= 0.99 * mu * Fn or nonzero slip).
struct OmpContactFrictionStats : public ChContactContainer::ReportContactCallback {
    const ChContactable* target = nullptr;
    int matched = 0;
    int sliding = 0;
    double tang_sum = 0.0;
    double tang_max = 0.0;

    static double ContactableFriction(ChContactable* obj) {
        if (auto* b = dynamic_cast<ChBody*>(obj)) {
            if (auto cm = b->GetCollisionModel()) {
                for (const auto& inst : cm->GetShapeInstances()) {
                    if (inst.shape && inst.shape->GetMaterial()) {
                        const double mu = inst.shape->GetMaterial()->GetSlidingFriction();
                        return mu >= 0.0 ? mu : inst.shape->GetMaterial()->GetStaticFriction();
                    }
                }
            }
        }
        return -1.0;
    }

    static ChVector3d ContactableVelAt(ChContactable* obj, const ChVector3d& p, bool& ok) {
        if (auto* b = dynamic_cast<ChBody*>(obj)) {
            ok = true;
            return b->GetPosDt() + Vcross(b->GetAngVelParent(), p - b->GetPos());
        }
        ok = false;
        return VNULL;
    }

    bool OnReportContact(const ChVector3d& pA,
                         const ChVector3d& pB,
                         const ChMatrix33<>& plane_coord,
                         double,
                         double,
                         const ChVector3d& react_forces,
                         const ChVector3d&,
                         ChContactable* objA,
                         ChContactable* objB,
                         int) override {
        if (target && objA != target && objB != target)
            return true;
        ++matched;
        const double fn = std::abs(react_forces.x());
        const double ft = std::hypot(react_forces.y(), react_forces.z());
        tang_sum += ft;
        tang_max = std::max(tang_max, ft);
        if (fn > 1e-12) {
            const double muA = ContactableFriction(objA);
            const double muB = ContactableFriction(objB);
            double mu = -1.0;
            if (muA >= 0.0 && muB >= 0.0)
                mu = 0.5 * (muA + muB);
            else if (muA >= 0.0)
                mu = muA;
            else if (muB >= 0.0)
                mu = muB;
            bool is_sliding = (mu > 1e-9 && ft >= 0.99 * mu * fn);
            if (!is_sliding) {
                bool okA = false, okB = false;
                const ChVector3d vA = ContactableVelAt(objA, pA, okA);
                const ChVector3d vB = ContactableVelAt(objB, pB, okB);
                if (okA && okB) {
                    const ChVector3d v_loc = plane_coord.transpose() * (vB - vA);
                    const double v_slip = std::hypot(v_loc.y(), v_loc.z());
                    if (v_slip > 1e-4 && (ft > 1e-12 || mu <= 1e-9))
                        is_sliding = true;
                }
            }
            if (is_sliding)
                ++sliding;
        }
        return true;
    }
};
}  // namespace

extern "C" {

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

int omp_contact_friction_stats(OmpSys* s, int body_id, double* tang_sum, double* tang_max, int* sliding_count) {
    if (tang_sum)
        *tang_sum = 0.0;
    if (tang_max)
        *tang_max = 0.0;
    if (sliding_count)
        *sliding_count = 0;
    if (!s)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        auto cc = s->sys.GetContactContainer();
        if (!cc)
            return 0;
        auto cb = chrono_types::make_shared<OmpContactFrictionStats>();
        if (body_id >= 0) {
            if (body_id >= (int)s->bodies.size())
                return 0;
            cb->target = s->bodies[body_id].get();
        }
        cc->ReportAllContacts(cb);
        if (tang_sum)
            *tang_sum = cb->tang_sum;
        if (tang_max)
            *tang_max = cb->tang_max;
        if (sliding_count)
            *sliding_count = cb->sliding;
        return cb->matched;
    });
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
    if (auto* plate = c->GetPlate())
        AutoCollisionSize(s, *plate, 0.5 * std::min({lx, ly, lz}));
    s->sys.Add(c);
    return 0;
    OMP_CATCH(-1)
}

void omp_sys_set_collision_envelope(OmpSys* s, double envelope, double margin) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        s->user_envelope = envelope > 0.0;
        s->user_margin = margin > 0.0;
        s->default_envelope = envelope > 0.0 ? envelope : (s->nsc ? 0.03 : 0.0);
        s->default_margin = margin > 0.0 ? margin : 0.01;
        // Also synchronize Chrono's process-global defaults (serialized by assembly_lock during
        // assembly) so FEA ChContactSurfaceMesh and Chrono::Vehicle subsystems that read
        // ChCollisionModel::GetDefaultSuggestedEnvelope/Margin() match this system's settings.
        ChCollisionModel::SetDefaultSuggestedEnvelope(s->default_envelope);
        ChCollisionModel::SetDefaultSuggestedMargin(s->default_margin);
    });
}

void omp_sys_get_collision_envelope(const OmpSys* s, double out[2]) {
    if (!out)
        return;
    if (!s) {
        out[0] = 0.0;
        out[1] = 0.01;
        return;
    }
    out[0] = s->default_envelope;
    out[1] = s->default_margin;
}

void omp_set_collision_envelope(double envelope, double margin) {
    // No longer mutates Chrono's process-global ChCollisionModel defaults (eliminates cross-system data races).
    // Call omp_sys_set_collision_envelope(s, envelope, margin) to configure per-system values.
    (void)envelope;
    (void)margin;
}

void omp_get_collision_envelope(double out[2]) {
    if (!out)
        return;
    try {
        out[0] = ChCollisionModel::GetDefaultSuggestedEnvelope();
        out[1] = ChCollisionModel::GetDefaultSuggestedMargin();
    } catch (...) {
        out[0] = 0.0;
        out[1] = 0.01;
    }
}

void omp_set_multicore_envelope(OmpSys* s, double envelope) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
#ifdef OMP_HAVE_MULTICORE
        if (s->multicore)
            static_cast<ChSystemMulticore*>(&s->sys)->GetSettings()->collision.collision_envelope = envelope;
#else
        (void)envelope;
#endif
    });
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
        if (auto cm = static_cast<ChParticle&>(c->Particle((unsigned int)i)).GetCollisionModel())
            ApplyCollisionModel(s, cm.get(), radius);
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
        if (auto cm = static_cast<ChParticle&>(c->Particle((unsigned int)i)).GetCollisionModel())
            ApplyCollisionModel(s, cm.get(), radius);
    }
    s->sys.Add(c);
    s->clouds.push_back(c);
    return (int)s->clouds.size() - 1;
    OMP_CATCH(-1)
}

int omp_particles_get(OmpSys* s, int cloud, double* out, int max) {
    if (!s || !out || max <= 0)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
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
    });
}

int omp_particles_get_vel(OmpSys* s, int cloud, double* out, int max) {
    if (!s || !out || max <= 0)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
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
    });
}

int omp_particles_set_forces(OmpSys* s, int cloud, const double* forces, int n) {
    if (!s)
        return 0;
    return omp_guarded(s, 0, [&]() -> int {
        if (cloud < 0 || cloud >= (int)s->clouds.size())
            return 0;
        auto& c = s->clouds[cloud];
        int count = (int)c->GetNumParticles();
        int k = (forces && n > 0) ? std::min(count, n) : 0;
        for (int i = 0; i < k; i++) {
            static_cast<ChParticle&>(c->Particle(i)).UserForce = ChVector3d(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
        }
        for (int i = k; i < count; i++) {
            static_cast<ChParticle&>(c->Particle(i)).UserForce = ChVector3d(0, 0, 0);
        }
        return k;
    });
}

}  // extern "C"
