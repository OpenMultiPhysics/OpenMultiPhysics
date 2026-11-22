// CAD import (STEP / IGES / BREP) through OpenCASCADE: the shape is triangulated with
// BRepMesh_IncrementalMesh and returned as one triangle surface (metres). Compiled with
// OMP_HAVE_OCC when CMake finds OpenCASCADE; otherwise the functions report that CAD
// import is unavailable.
#include "omp_chrono.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#ifdef OMP_HAVE_OCC
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <IGESControl_Reader.hxx>
#include <Interface_Static.hxx>
#include <Poly_Triangulation.hxx>
#include <STEPControl_Reader.hxx>
#include <Standard_Failure.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#endif

namespace {
std::vector<double> g_verts;
std::vector<int> g_tris;
std::string g_err;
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
    g_err = "this build has no OpenCASCADE: install it (e.g. 'brew install opencascade') and rebuild to import STEP / IGES / BREP files, or export the CAD model to STL / OBJ";
    return -1;
#else
    try {
        std::string p(path ? path : "");
        std::string ext = p.substr(p.find_last_of('.') + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        TopoDS_Shape shape;
        if (ext == "step" || ext == "stp") {
            Interface_Static::SetCVal("xstep.cascade.unit", "M");
            STEPControl_Reader r;
            if (r.ReadFile(p.c_str()) != IFSelect_RetDone)
                throw std::runtime_error("cannot read STEP file " + p);
            r.TransferRoots();
            shape = r.OneShape();
        } else if (ext == "iges" || ext == "igs") {
            Interface_Static::SetCVal("xstep.cascade.unit", "M");
            IGESControl_Reader r;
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
        double defl = deflection > 0 ? deflection : 1e-3;
        BRepMesh_IncrementalMesh mesher(shape, defl, false, 0.35, true);
        for (TopExp_Explorer ex(shape, TopAbs_FACE); ex.More(); ex.Next()) {
            const TopoDS_Face& f = TopoDS::Face(ex.Current());
            TopLoc_Location loc;
            Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(f, loc);
            if (tri.IsNull())
                continue;
            gp_Trsf tr = loc.Transformation();
            int base = (int)(g_verts.size() / 3);
            for (int i = 1; i <= tri->NbNodes(); i++) {
                gp_Pnt q = tri->Node(i).Transformed(tr);
                g_verts.push_back(q.X());
                g_verts.push_back(q.Y());
                g_verts.push_back(q.Z());
            }
            bool rev = f.Orientation() == TopAbs_REVERSED;
            for (int j = 1; j <= tri->NbTriangles(); j++) {
                int a, b, c;
                tri->Triangle(j).Get(a, b, c);
                if (rev)
                    std::swap(b, c);
                g_tris.push_back(base + a - 1);
                g_tris.push_back(base + b - 1);
                g_tris.push_back(base + c - 1);
            }
        }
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
}
