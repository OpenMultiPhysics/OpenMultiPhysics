// OpenCASCADE B-rep CAD kernel bridge: STEP / IGES / BREP import, BREP serialization,
// B-rep primitives, sweeps, transforms, booleans, fillets/chamfers, tessellation with
// face/edge/vertex IDs, and mass properties. Compiled with OMP_HAVE_OCC when CMake finds
// OpenCASCADE; otherwise every entry point sets an informative error and fails cleanly.
#include "omp_chrono.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef OMP_HAVE_OCC
#include <BRepAdaptor_Curve.hxx>
#include <BRepAlgoAPI_BuilderAlgo.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepFilletAPI_MakeChamfer.hxx>
#include <BRepFilletAPI_MakeFillet.hxx>
#include <BRepGProp.hxx>
#include <BRepLib.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCone.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BRepPrimAPI_MakeRevol.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <BRepPrimAPI_MakeTorus.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <GCPnts_UniformDeflection.hxx>
#include <GProp_GProps.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <IGESControl_Reader.hxx>
#include <Interface_Static.hxx>
#include <Poly_Triangulation.hxx>
#include <Precision.hxx>
#include <STEPControl_Reader.hxx>
#include <ShapeFix_Shape.hxx>
#include <Standard_Failure.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_FormatVersion.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopTools_ListOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Solid.hxx>
#include <TopoDS_Vertex.hxx>
#include <gp_Ax1.hxx>
#include <gp_Ax2.hxx>
#include <gp_Dir.hxx>
#include <gp_Mat.hxx>
#include <gp_Pnt.hxx>
#include <gp_Quaternion.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>
#endif

struct OmpCadMesh {
    std::vector<double> verts;
    std::vector<unsigned int> tris;
    std::vector<unsigned int> face_ids;
    std::vector<double> edge_pts;
    std::vector<unsigned int> edge_segs;
    std::vector<unsigned int> edge_ids;
    std::vector<double> vertices;
};

namespace {
thread_local std::vector<double> g_verts;
thread_local std::vector<int> g_tris;
thread_local std::string g_err;

#ifndef OMP_HAVE_OCC
const char* kNoOccMsg =
    "this build has no OpenCASCADE: install it (e.g. 'brew install opencascade') and rebuild "
    "to use CAD geometry / STEP / IGES / BREP";
#endif

#ifdef OMP_HAVE_OCC
constexpr double kPi = 3.14159265358979323846;
std::mutex g_reg_mtx;
std::mutex g_io_mtx;
std::mutex g_mesh_mtx;
std::unordered_map<int64_t, TopoDS_Shape> g_shapes;
int64_t g_next_id = 1;

int64_t reg_insert(const TopoDS_Shape& s) {
    if (s.IsNull())
        throw std::runtime_error("OpenCASCADE produced a null shape");
    std::lock_guard<std::mutex> lk(g_reg_mtx);
    int64_t id = g_next_id++;
    g_shapes.emplace(id, s);
    return id;
}

TopoDS_Shape reg_get(int64_t id) {
    std::lock_guard<std::mutex> lk(g_reg_mtx);
    auto it = g_shapes.find(id);
    if (it == g_shapes.end())
        throw std::runtime_error("invalid CAD shape handle");
    return it->second;
}

// Rotation matrix R = Rz * Ry * Rx (extrinsic X, then Y, then Z, in degrees), matching fe::geom::rot_matrix.
gp_Trsf make_trsf(const double translate[3], const double rot_deg[3], double scale) {
    double rx = rot_deg ? rot_deg[0] * (kPi / 180.0) : 0.0;
    double ry = rot_deg ? rot_deg[1] * (kPi / 180.0) : 0.0;
    double rz = rot_deg ? rot_deg[2] * (kPi / 180.0) : 0.0;
    double sx = std::sin(rx), cx = std::cos(rx);
    double sy = std::sin(ry), cy = std::cos(ry);
    double sz = std::sin(rz), cz = std::cos(rz);

    double r00 = cz * cy;
    double r01 = cz * sy * sx - sz * cx;
    double r02 = cz * sy * cx + sz * sx;
    double r10 = sz * cy;
    double r11 = sz * sy * sx + cz * cx;
    double r12 = sz * sy * cx - cz * sx;
    double r20 = -sy;
    double r21 = cy * sx;
    double r22 = cy * cx;

    gp_Trsf total;
    if (translate && (translate[0] != 0.0 || translate[1] != 0.0 || translate[2] != 0.0)) {
        gp_Trsf tt;
        tt.SetTranslation(gp_Vec(translate[0], translate[1], translate[2]));
        total.Multiply(tt);
    }
    if (rx != 0.0 || ry != 0.0 || rz != 0.0) {
        gp_Trsf tr;
        gp_Mat m(r00, r01, r02, r10, r11, r12, r20, r21, r22);
        tr.SetRotation(gp_Quaternion(m));
        total.Multiply(tr);
    }
    if (std::abs(scale - 1.0) > 1e-15) {
        gp_Trsf ts;
        ts.SetScale(gp_Pnt(0.0, 0.0, 0.0), scale);
        total.Multiply(ts);
    }
    return total;
}

TopoDS_Shape read_cad_file(const char* path, bool fix_shape) {
    std::string p(path ? path : "");
    if (p.empty())
        throw std::runtime_error("empty CAD file path");
    auto dot = p.find_last_of('.');
    std::string ext = (dot == std::string::npos) ? std::string() : p.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });

    TopoDS_Shape shape;
    if (ext == "step" || ext == "stp") {
        std::lock_guard<std::mutex> lk(g_io_mtx);
        // Construct STEPControl_Reader first so STEPControl_Controller::Init() registers
        // xstep.cascade.unit before SetCVal; also enforce 1000 mm/m on the loaded model.
        STEPControl_Reader r;
        Interface_Static::SetCVal("xstep.cascade.unit", "M");
        if (r.ReadFile(p.c_str()) != IFSelect_RetDone)
            throw std::runtime_error("cannot read STEP file " + p);
        r.SetSystemLengthUnit(1000.0);
        r.TransferRoots();
        shape = r.OneShape();
    } else if (ext == "iges" || ext == "igs") {
        std::lock_guard<std::mutex> lk(g_io_mtx);
        IGESControl_Reader r;
        Interface_Static::SetCVal("xstep.cascade.unit", "M");
        if (r.ReadFile(p.c_str()) != IFSelect_RetDone)
            throw std::runtime_error("cannot read IGES file " + p);
        r.TransferRoots();
        shape = r.OneShape();
    } else if (ext == "brep" || ext == "brp") {
        BRep_Builder b;
        if (!BRepTools::Read(shape, p.c_str(), b))
            throw std::runtime_error("cannot read BREP file " + p);
    } else {
        throw std::runtime_error("unsupported CAD format ." + ext);
    }

    if (shape.IsNull())
        throw std::runtime_error("the CAD file contains no shape");

    if (fix_shape) {
        ShapeFix_Shape fixer(shape);
        fixer.Perform();
        TopoDS_Shape fixed = fixer.Shape();
        if (!fixed.IsNull())
            shape = fixed;
    }
    return shape;
}

TopoDS_Face make_poly2d_face(const double* poly2d, int npts, const double origin[3], const double rot_deg[3]) {
    if (!poly2d || npts < 3)
        throw std::runtime_error("2D profile requires at least 3 points");

    std::vector<std::pair<double, double>> pts;
    pts.reserve((size_t)npts);
    const double tol = Precision::Confusion();
    for (int i = 0; i < npts; i++) {
        double x = poly2d[2 * i];
        double y = poly2d[2 * i + 1];
        if (!pts.empty()) {
            double dx = x - pts.back().first;
            double dy = y - pts.back().second;
            if (dx * dx + dy * dy <= tol * tol)
                continue;
        }
        pts.emplace_back(x, y);
    }
    if (pts.size() >= 2) {
        double dx = pts.front().first - pts.back().first;
        double dy = pts.front().second - pts.back().second;
        if (dx * dx + dy * dy <= tol * tol)
            pts.pop_back();
    }
    if (pts.size() < 3)
        throw std::runtime_error("2D profile has fewer than 3 distinct points");

    double area2 = 0.0;
    for (size_t i = 0; i < pts.size(); i++) {
        size_t j = (i + 1) % pts.size();
        area2 += pts[i].first * pts[j].second - pts[j].first * pts[i].second;
    }
    if (std::abs(area2) <= 1e-24)
        throw std::runtime_error("2D profile has zero area");
    if (area2 < 0.0)
        std::reverse(pts.begin(), pts.end());

    gp_Trsf tr = make_trsf(origin, rot_deg, 1.0);
    BRepBuilderAPI_MakePolygon poly;
    for (const auto& q : pts) {
        gp_Pnt p(q.first, q.second, 0.0);
        p.Transform(tr);
        poly.Add(p);
    }
    poly.Close();
    if (!poly.IsDone())
        throw std::runtime_error("failed to build closed polygon wire");

    BRepBuilderAPI_MakeFace mkface(poly.Wire(), Standard_True);
    if (!mkface.IsDone())
        throw std::runtime_error("failed to build planar face from 2D profile");
    return mkface.Face();
}

void orient_solids_outward(TopoDS_Shape& shape) {
    if (shape.ShapeType() == TopAbs_SOLID) {
        TopoDS_Solid sol = TopoDS::Solid(shape);
        BRepLib::OrientClosedSolid(sol);
        shape = sol;
        return;
    }
    GProp_GProps vprops;
    BRepGProp::VolumeProperties(shape, vprops);
    if (vprops.Mass() < 0.0) {
        shape.Reverse();
    }
}

void tessellate_shape(const TopoDS_Shape& shape, double deflection, OmpCadMesh& out) {
    std::lock_guard<std::mutex> lk(g_mesh_mtx);
    double defl = deflection > 0.0 ? deflection : 1e-3;
    BRepMesh_IncrementalMesh mesher(shape, defl, Standard_False, 0.35, Standard_True);
    (void)mesher;

    TopTools_IndexedMapOfShape fmap, emap, vmap;
    TopExp::MapShapes(shape, TopAbs_FACE, fmap);
    TopExp::MapShapes(shape, TopAbs_EDGE, emap);
    TopExp::MapShapes(shape, TopAbs_VERTEX, vmap);

    for (int fi = 1; fi <= fmap.Extent(); fi++) {
        const TopoDS_Face& f = TopoDS::Face(fmap(fi));
        unsigned int face_id = (unsigned int)(fi - 1);
        TopLoc_Location loc;
        Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(f, loc);
        if (tri.IsNull())
            continue;
        gp_Trsf tr = loc.Transformation();
        unsigned int base = (unsigned int)(out.verts.size() / 3);
        for (int i = 1; i <= tri->NbNodes(); i++) {
            gp_Pnt q = tri->Node(i).Transformed(tr);
            out.verts.push_back(q.X());
            out.verts.push_back(q.Y());
            out.verts.push_back(q.Z());
        }
        bool rev = f.Orientation() == TopAbs_REVERSED;
        for (int j = 1; j <= tri->NbTriangles(); j++) {
            int a, b, c;
            tri->Triangle(j).Get(a, b, c);
            if (rev)
                std::swap(b, c);
            out.tris.push_back(base + (unsigned int)(a - 1));
            out.tris.push_back(base + (unsigned int)(b - 1));
            out.tris.push_back(base + (unsigned int)(c - 1));
            out.face_ids.push_back(face_id);
        }
    }

    for (int ei = 1; ei <= emap.Extent(); ei++) {
        const TopoDS_Edge& e = TopoDS::Edge(emap(ei));
        if (BRep_Tool::Degenerated(e))
            continue;
        unsigned int edge_id = (unsigned int)(ei - 1);

        std::vector<gp_Pnt> pts;
        try {
            BRepAdaptor_Curve curve(e);
            GCPnts_UniformDeflection algo(curve, defl);
            if (algo.IsDone() && algo.NbPoints() >= 2) {
                pts.reserve((size_t)algo.NbPoints());
                for (int k = 1; k <= algo.NbPoints(); k++)
                    pts.push_back(algo.Value(k));
            } else {
                double u0 = curve.FirstParameter();
                double u1 = curve.LastParameter();
                int ns = (curve.GetType() == GeomAbs_Line) ? 2 : 17;
                pts.reserve((size_t)ns);
                for (int k = 0; k < ns; k++) {
                    double u = u0 + (u1 - u0) * ((double)k / (double)(ns - 1));
                    pts.push_back(curve.Value(u));
                }
            }
        } catch (const Standard_Failure&) {
            continue;
        }

        if (pts.size() < 2)
            continue;

        unsigned int base = (unsigned int)(out.edge_pts.size() / 3);
        for (const auto& p : pts) {
            out.edge_pts.push_back(p.X());
            out.edge_pts.push_back(p.Y());
            out.edge_pts.push_back(p.Z());
        }
        for (size_t k = 0; k + 1 < pts.size(); k++) {
            out.edge_segs.push_back(base + (unsigned int)k);
            out.edge_segs.push_back(base + (unsigned int)(k + 1));
            out.edge_ids.push_back(edge_id);
        }
    }

    out.vertices.reserve((size_t)vmap.Extent() * 3);
    for (int vi = 1; vi <= vmap.Extent(); vi++) {
        const TopoDS_Vertex& v = TopoDS::Vertex(vmap(vi));
        gp_Pnt p = BRep_Tool::Pnt(v);
        out.vertices.push_back(p.X());
        out.vertices.push_back(p.Y());
        out.vertices.push_back(p.Z());
    }
}

template <typename Fn>
int64_t run_handle_op(Fn&& fn) {
    g_err.clear();
    try {
        TopoDS_Shape s = fn();
        return reg_insert(s);
    } catch (const Standard_Failure& e) {
        g_err = std::string("OpenCASCADE: ") + (e.GetMessageString() ? e.GetMessageString() : "error");
    } catch (const std::exception& e) {
        g_err = e.what();
    }
    return -1;
}
#endif
}  // namespace

extern "C" {

int omp_cad_available(void) {
#ifdef OMP_HAVE_OCC
    return 1;
#else
    return 0;
#endif
}

const char* omp_cad_error(void) {
    return g_err.c_str();
}

int omp_cad_load(const char* path, double deflection, int* nv, int* nt) {
    g_verts.clear();
    g_tris.clear();
    g_err.clear();
    *nv = 0;
    *nt = 0;
#ifndef OMP_HAVE_OCC
    (void)path;
    (void)deflection;
    g_err = kNoOccMsg;
    return -1;
#else
    try {
        TopoDS_Shape shape = read_cad_file(path, false);
        OmpCadMesh mesh;
        tessellate_shape(shape, deflection, mesh);
        g_verts = std::move(mesh.verts);
        g_tris.resize(mesh.tris.size());
        for (size_t i = 0; i < mesh.tris.size(); i++)
            g_tris[i] = (int)mesh.tris[i];
        *nv = (int)(g_verts.size() / 3);
        *nt = (int)(g_tris.size() / 3);
        if (*nt == 0)
            throw std::runtime_error("the CAD shape has no faces to triangulate");
        return 0;
    } catch (const Standard_Failure& e) {
        g_err = std::string("OpenCASCADE: ") + (e.GetMessageString() ? e.GetMessageString() : "error");
    } catch (const std::exception& e) {
        g_err = e.what();
    }
    return -1;
#endif
}

void omp_cad_get(double* verts, int* tris) {
    std::copy(g_verts.begin(), g_verts.end(), verts);
    std::copy(g_tris.begin(), g_tris.end(), tris);
}

void omp_cad_free(int64_t handle) {
#ifdef OMP_HAVE_OCC
    if (handle <= 0)
        return;
    std::lock_guard<std::mutex> lk(g_reg_mtx);
    g_shapes.erase(handle);
#else
    (void)handle;
#endif
}

void omp_cad_free_buf(void* ptr) {
    std::free(ptr);
}

int64_t omp_cad_from_file(const char* path) {
#ifndef OMP_HAVE_OCC
    (void)path;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() { return read_cad_file(path, true); });
#endif
}

int64_t omp_cad_from_brep(const unsigned char* data, int len) {
#ifndef OMP_HAVE_OCC
    (void)data;
    (void)len;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!data || len <= 0)
            throw std::runtime_error("empty BREP buffer");
        std::istringstream iss(std::string(reinterpret_cast<const char*>(data), (size_t)len), std::ios::binary);
        TopoDS_Shape shape;
        BRep_Builder builder;
        BRepTools::Read(shape, iss, builder);
        if (shape.IsNull())
            throw std::runtime_error("failed to parse BREP data");
        return shape;
    });
#endif
}

int omp_cad_to_brep(int64_t handle, unsigned char** out_buf, int* out_len) {
    g_err.clear();
    if (out_buf)
        *out_buf = nullptr;
    if (out_len)
        *out_len = 0;
#ifndef OMP_HAVE_OCC
    (void)handle;
    g_err = kNoOccMsg;
    return -1;
#else
    try {
        if (!out_buf || !out_len)
            throw std::runtime_error("null output buffer pointer");
        TopoDS_Shape shape = reg_get(handle);
        std::ostringstream oss(std::ios::binary);
        BRepTools::Write(shape, oss, Standard_False, Standard_False, TopTools_FormatVersion_VERSION_1);
        if (!oss.good())
            throw std::runtime_error("failed to serialize shape to BREP");
        std::string s = oss.str();
        unsigned char* buf = (unsigned char*)std::malloc(s.empty() ? 1 : s.size());
        if (!buf)
            throw std::runtime_error("out of memory serializing BREP");
        if (!s.empty())
            std::memcpy(buf, s.data(), s.size());
        *out_buf = buf;
        *out_len = (int)s.size();
        return 0;
    } catch (const Standard_Failure& e) {
        g_err = std::string("OpenCASCADE: ") + (e.GetMessageString() ? e.GetMessageString() : "error");
    } catch (const std::exception& e) {
        g_err = e.what();
    }
    return -1;
#endif
}

int64_t omp_cad_box(const double center[3], const double size[3], const double rot_deg[3]) {
#ifndef OMP_HAVE_OCC
    (void)center;
    (void)size;
    (void)rot_deg;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!center || !size)
            throw std::runtime_error("null pointer in omp_cad_box");
        double sx = size[0], sy = size[1], sz = size[2];
        double eps = Precision::Confusion();
        if (sx <= eps || sy <= eps || sz <= eps)
            throw std::runtime_error("box dimensions must be positive");
        BRepPrimAPI_MakeBox mk(gp_Pnt(-0.5 * sx, -0.5 * sy, -0.5 * sz), sx, sy, sz);
        TopoDS_Shape box = mk.Shape();
        gp_Trsf tr = make_trsf(center, rot_deg, 1.0);
        if (tr.Form() != gp_Identity)
            box = BRepBuilderAPI_Transform(box, tr, Standard_True).Shape();
        return box;
    });
#endif
}

int64_t omp_cad_sphere(const double center[3], double r) {
#ifndef OMP_HAVE_OCC
    (void)center;
    (void)r;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!center)
            throw std::runtime_error("null pointer in omp_cad_sphere");
        if (r <= Precision::Confusion())
            throw std::runtime_error("sphere radius must be positive");
        return BRepPrimAPI_MakeSphere(gp_Pnt(center[0], center[1], center[2]), r).Shape();
    });
#endif
}

int64_t omp_cad_cylinder(const double a[3], const double b[3], double r) {
#ifndef OMP_HAVE_OCC
    (void)a;
    (void)b;
    (void)r;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!a || !b)
            throw std::runtime_error("null pointer in omp_cad_cylinder");
        if (r <= Precision::Confusion())
            throw std::runtime_error("cylinder radius must be positive");
        gp_Vec d(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        double h = d.Magnitude();
        if (h <= Precision::Confusion())
            throw std::runtime_error("cylinder endpoints are coincident");
        gp_Ax2 ax(gp_Pnt(a[0], a[1], a[2]), gp_Dir(d));
        return BRepPrimAPI_MakeCylinder(ax, r, h).Shape();
    });
#endif
}

int64_t omp_cad_cone(const double a[3], const double b[3], double ra, double rb) {
#ifndef OMP_HAVE_OCC
    (void)a;
    (void)b;
    (void)ra;
    (void)rb;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!a || !b)
            throw std::runtime_error("null pointer in omp_cad_cone");
        double r0 = ra < 0.0 ? 0.0 : ra;
        double r1 = rb < 0.0 ? 0.0 : rb;
        if (ra < -Precision::Confusion() || rb < -Precision::Confusion())
            throw std::runtime_error("cone radii must be non-negative");
        if (r0 <= Precision::Confusion() && r1 <= Precision::Confusion())
            throw std::runtime_error("at least one cone radius must be positive");
        gp_Vec d(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        double h = d.Magnitude();
        if (h <= Precision::Confusion())
            throw std::runtime_error("cone endpoints are coincident");
        gp_Ax2 ax(gp_Pnt(a[0], a[1], a[2]), gp_Dir(d));
        if (std::abs(r0 - r1) < 1e-12)
            return BRepPrimAPI_MakeCylinder(ax, 0.5 * (r0 + r1), h).Shape();
        if (r0 < 1e-15)
            r0 = 0.0;
        if (r1 < 1e-15)
            r1 = 0.0;
        return BRepPrimAPI_MakeCone(ax, r0, r1, h).Shape();
    });
#endif
}

int64_t omp_cad_torus(const double center[3], const double axis[3], double major, double minor) {
#ifndef OMP_HAVE_OCC
    (void)center;
    (void)axis;
    (void)major;
    (void)minor;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!center || !axis)
            throw std::runtime_error("null pointer in omp_cad_torus");
        if (major <= Precision::Confusion() || minor <= Precision::Confusion())
            throw std::runtime_error("torus major and minor radii must be positive");
        gp_Vec axv(axis[0], axis[1], axis[2]);
        if (axv.Magnitude() <= 1e-15)
            throw std::runtime_error("torus axis vector is zero");
        gp_Ax2 ax(gp_Pnt(center[0], center[1], center[2]), gp_Dir(axv));
        return BRepPrimAPI_MakeTorus(ax, major, minor).Shape();
    });
#endif
}

int64_t omp_cad_prism(const double* poly2d, int npts, const double origin[3], const double rot_deg[3], const double dir[3]) {
#ifndef OMP_HAVE_OCC
    (void)poly2d;
    (void)npts;
    (void)origin;
    (void)rot_deg;
    (void)dir;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!dir)
            throw std::runtime_error("null extrusion direction");
        gp_Vec v(dir[0], dir[1], dir[2]);
        if (v.Magnitude() <= Precision::Confusion())
            throw std::runtime_error("prism extrusion vector is too short");
        TopoDS_Face face = make_poly2d_face(poly2d, npts, origin, rot_deg);
        BRepPrimAPI_MakePrism mk(face, v, Standard_True);
        if (!mk.IsDone())
            throw std::runtime_error("prism sweep failed");
        TopoDS_Shape res = mk.Shape();
        orient_solids_outward(res);
        return res;
    });
#endif
}

int64_t omp_cad_revol(const double* poly2d, int npts, const double origin[3], const double rot_deg[3],
                      const double axis_origin[3], const double axis_dir[3], double angle_deg) {
#ifndef OMP_HAVE_OCC
    (void)poly2d;
    (void)npts;
    (void)origin;
    (void)rot_deg;
    (void)axis_origin;
    (void)axis_dir;
    (void)angle_deg;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (!axis_origin || !axis_dir)
            throw std::runtime_error("null axis pointer in omp_cad_revol");
        if (std::abs(angle_deg) <= 1e-9)
            throw std::runtime_error("revolve angle must be non-zero");
        gp_Vec axv(axis_dir[0], axis_dir[1], axis_dir[2]);
        if (axv.Magnitude() <= 1e-15)
            throw std::runtime_error("revolve axis direction is zero");
        double ang = angle_deg * (kPi / 180.0);
        if (ang < 0.0) {
            axv.Reverse();
            ang = -ang;
        }
        gp_Ax1 ax(gp_Pnt(axis_origin[0], axis_origin[1], axis_origin[2]), gp_Dir(axv));
        TopoDS_Face face = make_poly2d_face(poly2d, npts, origin, rot_deg);
        TopoDS_Shape res;
        if (ang >= 2.0 * kPi - 1e-9) {
            BRepPrimAPI_MakeRevol mk(face, ax, Standard_True);
            if (!mk.IsDone())
                throw std::runtime_error("full revolution sweep failed");
            res = mk.Shape();
        } else {
            BRepPrimAPI_MakeRevol mk(face, ax, ang, Standard_True);
            if (!mk.IsDone())
                throw std::runtime_error("revolution sweep failed");
            res = mk.Shape();
        }
        orient_solids_outward(res);
        return res;
    });
#endif
}

int64_t omp_cad_transform(int64_t handle, const double translate[3], const double rot_deg[3], double scale) {
#ifndef OMP_HAVE_OCC
    (void)handle;
    (void)translate;
    (void)rot_deg;
    (void)scale;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (scale <= 0.0)
            throw std::runtime_error("transform scale must be positive");
        TopoDS_Shape s = reg_get(handle);
        gp_Trsf tr = make_trsf(translate, rot_deg, scale);
        return BRepBuilderAPI_Transform(s, tr, Standard_True).Shape();
    });
#endif
}

int64_t omp_cad_boolean(int64_t a, int64_t b, int op) {
#ifndef OMP_HAVE_OCC
    (void)a;
    (void)b;
    (void)op;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        TopoDS_Shape sa = reg_get(a);
        TopoDS_Shape sb = reg_get(b);
        TopoDS_Shape res;
        switch (op) {
            case 0: {
                BRepAlgoAPI_Fuse algo(sa, sb);
                algo.Build();
                if (!algo.IsDone())
                    throw std::runtime_error("boolean fuse failed");
                res = algo.Shape();
                break;
            }
            case 1: {
                BRepAlgoAPI_Cut algo(sa, sb);
                algo.Build();
                if (!algo.IsDone())
                    throw std::runtime_error("boolean cut failed");
                res = algo.Shape();
                break;
            }
            case 2: {
                BRepAlgoAPI_Common algo(sa, sb);
                algo.Build();
                if (!algo.IsDone())
                    throw std::runtime_error("boolean common failed");
                res = algo.Shape();
                break;
            }
            case 3: {
                TopTools_ListOfShape args;
                args.Append(sa);
                args.Append(sb);
                BRepAlgoAPI_BuilderAlgo algo;
                algo.SetArguments(args);
                algo.Build();
                if (!algo.IsDone())
                    throw std::runtime_error("boolean partition failed");
                res = algo.Shape();
                break;
            }
            default:
                throw std::runtime_error("unknown boolean operation code");
        }
        return res;
    });
#endif
}

int64_t omp_cad_fillet(int64_t handle, const unsigned int* edge_ids, int n_edges, double radius) {
#ifndef OMP_HAVE_OCC
    (void)handle;
    (void)edge_ids;
    (void)n_edges;
    (void)radius;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (radius <= Precision::Confusion())
            throw std::runtime_error("fillet radius must be positive");
        TopoDS_Shape s = reg_get(handle);
        if (n_edges <= 0 || !edge_ids)
            return s;
        TopTools_IndexedMapOfShape emap;
        TopExp::MapShapes(s, TopAbs_EDGE, emap);
        BRepFilletAPI_MakeFillet mk(s);
        int added = 0;
        for (int i = 0; i < n_edges; i++) {
            int idx = (int)edge_ids[i] + 1;
            if (idx < 1 || idx > emap.Extent())
                throw std::runtime_error("fillet edge id out of range");
            const TopoDS_Edge& e = TopoDS::Edge(emap(idx));
            if (BRep_Tool::Degenerated(e))
                continue;
            mk.Add(radius, e);
            added++;
        }
        if (added == 0)
            return s;
        mk.Build();
        if (!mk.IsDone())
            throw std::runtime_error("fillet operation failed");
        return mk.Shape();
    });
#endif
}

int64_t omp_cad_chamfer(int64_t handle, const unsigned int* edge_ids, int n_edges, double dist) {
#ifndef OMP_HAVE_OCC
    (void)handle;
    (void)edge_ids;
    (void)n_edges;
    (void)dist;
    g_err = kNoOccMsg;
    return -1;
#else
    return run_handle_op([&]() {
        if (dist <= Precision::Confusion())
            throw std::runtime_error("chamfer distance must be positive");
        TopoDS_Shape s = reg_get(handle);
        if (n_edges <= 0 || !edge_ids)
            return s;
        TopTools_IndexedMapOfShape emap;
        TopExp::MapShapes(s, TopAbs_EDGE, emap);
        BRepFilletAPI_MakeChamfer mk(s);
        int added = 0;
        for (int i = 0; i < n_edges; i++) {
            int idx = (int)edge_ids[i] + 1;
            if (idx < 1 || idx > emap.Extent())
                throw std::runtime_error("chamfer edge id out of range");
            const TopoDS_Edge& e = TopoDS::Edge(emap(idx));
            if (BRep_Tool::Degenerated(e))
                continue;
            mk.Add(dist, e);
            added++;
        }
        if (added == 0)
            return s;
        mk.Build();
        if (!mk.IsDone())
            throw std::runtime_error("chamfer operation failed");
        return mk.Shape();
    });
#endif
}

OmpCadMesh* omp_cad_tessellate(int64_t handle, double deflection,
                               int* nv, int* nt, int* nep, int* nes, int* nvert) {
    g_err.clear();
    if (nv) *nv = 0;
    if (nt) *nt = 0;
    if (nep) *nep = 0;
    if (nes) *nes = 0;
    if (nvert) *nvert = 0;
#ifndef OMP_HAVE_OCC
    (void)handle;
    (void)deflection;
    g_err = kNoOccMsg;
    return nullptr;
#else
    try {
        TopoDS_Shape shape = reg_get(handle);
        auto* mesh = new OmpCadMesh();
        tessellate_shape(shape, deflection, *mesh);
        if (nv) *nv = (int)(mesh->verts.size() / 3);
        if (nt) *nt = (int)(mesh->tris.size() / 3);
        if (nep) *nep = (int)(mesh->edge_pts.size() / 3);
        if (nes) *nes = (int)(mesh->edge_segs.size() / 2);
        if (nvert) *nvert = (int)(mesh->vertices.size() / 3);
        return mesh;
    } catch (const Standard_Failure& e) {
        g_err = std::string("OpenCASCADE: ") + (e.GetMessageString() ? e.GetMessageString() : "error");
    } catch (const std::exception& e) {
        g_err = e.what();
    }
    return nullptr;
#endif
}

void omp_cad_mesh_get(const OmpCadMesh* mesh,
                      double* verts, unsigned int* tris, unsigned int* face_ids,
                      double* edge_pts, unsigned int* edge_segs, unsigned int* edge_ids,
                      double* vertices) {
    if (!mesh)
        return;
    if (verts && !mesh->verts.empty())
        std::copy(mesh->verts.begin(), mesh->verts.end(), verts);
    if (tris && !mesh->tris.empty())
        std::copy(mesh->tris.begin(), mesh->tris.end(), tris);
    if (face_ids && !mesh->face_ids.empty())
        std::copy(mesh->face_ids.begin(), mesh->face_ids.end(), face_ids);
    if (edge_pts && !mesh->edge_pts.empty())
        std::copy(mesh->edge_pts.begin(), mesh->edge_pts.end(), edge_pts);
    if (edge_segs && !mesh->edge_segs.empty())
        std::copy(mesh->edge_segs.begin(), mesh->edge_segs.end(), edge_segs);
    if (edge_ids && !mesh->edge_ids.empty())
        std::copy(mesh->edge_ids.begin(), mesh->edge_ids.end(), edge_ids);
    if (vertices && !mesh->vertices.empty())
        std::copy(mesh->vertices.begin(), mesh->vertices.end(), vertices);
}

void omp_cad_mesh_free(OmpCadMesh* mesh) {
    delete mesh;
}

int omp_cad_mass_props(int64_t handle, double* volume, double* area, double centroid[3], double inertia[6]) {
    g_err.clear();
#ifndef OMP_HAVE_OCC
    (void)handle;
    (void)volume;
    (void)area;
    (void)centroid;
    (void)inertia;
    g_err = kNoOccMsg;
    return -1;
#else
    try {
        TopoDS_Shape shape = reg_get(handle);
        GProp_GProps sprops, vprops;
        BRepGProp::SurfaceProperties(shape, sprops);
        BRepGProp::VolumeProperties(shape, vprops);
        double a = sprops.Mass();
        double v = vprops.Mass();
        if (v < 0.0) {
            TopoDS_Shape rev = shape.Reversed();
            GProp_GProps rprops;
            BRepGProp::VolumeProperties(rev, rprops);
            vprops = rprops;
            v = vprops.Mass();
        }
        const GProp_GProps* active = (std::abs(v) > 1e-18) ? &vprops : ((a > 1e-18) ? &sprops : nullptr);
        if (volume)
            *volume = v;
        if (area)
            *area = a;
        if (active) {
            gp_Pnt c = active->CentreOfMass();
            gp_Mat m = active->MatrixOfInertia();
            if (centroid) {
                centroid[0] = c.X();
                centroid[1] = c.Y();
                centroid[2] = c.Z();
            }
            if (inertia) {
                inertia[0] = m(1, 1);
                inertia[1] = m(2, 2);
                inertia[2] = m(3, 3);
                inertia[3] = m(1, 2);
                inertia[4] = m(1, 3);
                inertia[5] = m(2, 3);
            }
        } else {
            if (centroid) {
                centroid[0] = centroid[1] = centroid[2] = 0.0;
            }
            if (inertia) {
                for (int i = 0; i < 6; i++)
                    inertia[i] = 0.0;
            }
        }
        return 0;
    } catch (const Standard_Failure& e) {
        g_err = std::string("OpenCASCADE: ") + (e.GetMessageString() ? e.GetMessageString() : "error");
    } catch (const std::exception& e) {
        g_err = e.what();
    }
    return -1;
#endif
}

}  // extern "C"
