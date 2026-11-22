#=============================================================================
# omp_chrono: thin C API over Project Chrono (Chrono::Core, Chrono::Modal,
# Chrono::Vehicle and the Chrono vehicle models) used by the OpenMultiPhysics
# Rust application.
#
# Configure with -DChrono_DIR=<chrono build or install dir>/cmake
#=============================================================================
cmake_minimum_required(VERSION 3.18)
cmake_policy(SET CMP0091 NEW)
project(omp_chrono CXX)

# Optional Chrono modules, requested in the same find_package call (ChronoConfig.cmake has an include
# guard, so a second find_package(Chrono ...) does not add components): Chrono::Multicore (parallel
# rigid-body / contact systems) and the sparse direct solvers (Intel oneMKL Pardiso, MUMPS)
set(OMP_OPTIONAL_MODULES Multicore PardisoMKL MUMPS)
find_package(Chrono COMPONENTS Modal Vehicle OPTIONAL_COMPONENTS ${OMP_OPTIONAL_MODULES} CONFIG REQUIRED)
set(OMP_CHRONO_TARGETS ${CHRONO_TARGETS})
# Chrono::Peridynamics is exported as a target but not registered as a find_package component
if(NOT TARGET Chrono::Chrono_peridynamics)
  message(FATAL_ERROR "Chrono was built without Chrono::Peridynamics (CH_ENABLE_MODULE_PERIDYNAMICS=ON, see scripts/build_chrono.sh)")
endif()
list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_peridynamics)
set(OMP_DEFS "")
foreach(opt ${OMP_OPTIONAL_MODULES})
  string(TOUPPER ${opt} OPT_UPPER)
  string(TOLOWER ${opt} OPT_LOWER)
  if(CHRONO_${OPT_UPPER}_FOUND AND TARGET Chrono::Chrono_${OPT_LOWER})
    list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_${OPT_LOWER})
    list(APPEND OMP_DEFS OMP_HAVE_${OPT_UPPER})
    message(STATUS "omp_chrono: Chrono::${opt} enabled")
  endif()
endforeach()
list(REMOVE_DUPLICATES OMP_CHRONO_TARGETS)

add_library(omp_chrono SHARED omp_chrono.cpp omp_vehicle.cpp omp_cad.cpp omp_peri.cpp omp_accel.cpp omp_chrono.h omp_internal.h)
target_compile_features(omp_chrono PRIVATE cxx_std_17)
target_link_libraries(omp_chrono PRIVATE ${OMP_CHRONO_TARGETS})
target_compile_definitions(omp_chrono PRIVATE ${OMP_DEFS})
if(TARGET Chrono::ChronoModels_vehicle)
  target_link_libraries(omp_chrono PRIVATE Chrono::ChronoModels_vehicle)
endif()
if(APPLE)
  # Apple Accelerate sparse solvers (used in place of Intel oneMKL Pardiso on Apple Silicon)
  target_link_libraries(omp_chrono PRIVATE "-framework Accelerate")
endif()
set_target_properties(omp_chrono PROPERTIES CXX_VISIBILITY_PRESET default)
if(WIN32)
  # the C API has no dllexport annotations
  set_target_properties(omp_chrono PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
target_compile_definitions(omp_chrono PRIVATE OMP_CHRONO_DATA="${CHRONO_DATA_DIR}")

# Optional CAD import (STEP / IGES / BREP) with OpenCASCADE. Point OpenCASCADE_DIR at
# <occt>/lib/cmake/opencascade if it is not found automatically (Homebrew: /opt/homebrew).
option(OMP_WITH_OCC "Import CAD files with OpenCASCADE when available" ON)
if(OMP_WITH_OCC)
  find_package(OpenCASCADE CONFIG QUIET)
endif()
if(OpenCASCADE_FOUND)
  message(STATUS "omp_chrono: OpenCASCADE ${OpenCASCADE_VERSION} found, CAD import enabled")
  target_compile_definitions(omp_chrono PRIVATE OMP_HAVE_OCC)
  target_include_directories(omp_chrono PRIVATE ${OpenCASCADE_INCLUDE_DIR})
  set(OMP_OCC_LIBS ${OpenCASCADE_FoundationClasses_LIBRARIES} ${OpenCASCADE_ModelingData_LIBRARIES}
                   ${OpenCASCADE_ModelingAlgorithms_LIBRARIES} ${OpenCASCADE_DataExchange_LIBRARIES})
  if(NOT OMP_OCC_LIBS)
    # OpenCASCADE < 7.8 (e.g. Debian / Ubuntu packages) has no per-module variables
    set(OMP_OCC_LIBS ${OpenCASCADE_LIBRARIES})
    if(NOT OMP_OCC_LIBS)
      set(OMP_OCC_LIBS TKernel TKMath TKG2d TKG3d TKGeomBase TKBRep TKGeomAlgo TKTopAlgo TKShHealing TKMesh TKXSBase TKSTEP TKIGES TKSTEPBase TKSTEPAttr TKSTEP209 TKXCAF TKLCAF TKCDF TKCAF TKBO TKPrim TKBool TKFillet TKOffset TKFeat TKHLR TKService TKV3d)
    endif()
  endif()
  target_link_libraries(omp_chrono PRIVATE ${OMP_OCC_LIBS})
else()
  message(STATUS "omp_chrono: OpenCASCADE not found, CAD (STEP / IGES) import disabled")
endif()
