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
set(OMP_OPTIONAL_MODULES Multicore PardisoMKL MUMPS FSI_TDPF Sensor FMI)
find_package(Chrono COMPONENTS Modal Vehicle OPTIONAL_COMPONENTS ${OMP_OPTIONAL_MODULES} CONFIG REQUIRED)
set(OMP_CHRONO_TARGETS ${CHRONO_TARGETS})
# Chrono::Peridynamics is exported as a target but not registered as a find_package component
if(NOT TARGET Chrono::Chrono_peridynamics)
  message(FATAL_ERROR "Chrono was built without Chrono::Peridynamics (CH_ENABLE_MODULE_PERIDYNAMICS=ON, see scripts/build_chrono.sh)")
endif()
list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_peridynamics)
set(OMP_DEFS "")
foreach(opt Multicore PardisoMKL MUMPS Sensor FMI)
  string(TOUPPER ${opt} OPT_UPPER)
  string(TOLOWER ${opt} OPT_LOWER)
  if(CHRONO_${OPT_UPPER}_FOUND AND TARGET Chrono::Chrono_${OPT_LOWER})
    list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_${OPT_LOWER})
    list(APPEND OMP_DEFS OMP_HAVE_${OPT_UPPER})
    message(STATUS "omp_chrono: Chrono::${opt} enabled")
  endif()
endforeach()
# Chrono::FSI_TDPF exports targets Chrono::Chrono_fsi + Chrono::Chrono_fsitdpf (note no underscore in target name)
if(CHRONO_FSI_TDPF_FOUND AND TARGET Chrono::Chrono_fsitdpf)
  list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_fsitdpf)
  if(TARGET Chrono::Chrono_fsi)
    list(APPEND OMP_CHRONO_TARGETS Chrono::Chrono_fsi)
  endif()
  list(APPEND OMP_DEFS OMP_HAVE_FSI_TDPF)
  message(STATUS "omp_chrono: Chrono::FSI_TDPF enabled")
endif()
list(REMOVE_DUPLICATES OMP_CHRONO_TARGETS)

add_library(omp_chrono SHARED omp_chrono.cpp omp_bodies.cpp omp_links.cpp omp_fea.cpp omp_solvers.cpp omp_modal_freq.cpp omp_chrono_c1.cpp omp_vehicle.cpp omp_cad.cpp omp_peri.cpp omp_accel.cpp omp_fea_ext.cpp omp_chrono.h omp_internal.h)
target_compile_features(omp_chrono PRIVATE cxx_std_17)
target_link_libraries(omp_chrono PRIVATE ${OMP_CHRONO_TARGETS})
target_compile_definitions(omp_chrono PRIVATE ${OMP_DEFS})
# keep the non-MPL2 parts of older Eigen releases out of the bridge, as in the Chrono build (scripts/build_chrono.sh): the
# bridge and Chrono use SparseLU / SparseQR with COLAMDOrdering only
target_compile_definitions(omp_chrono PRIVATE EIGEN_MPL2_ONLY)
if(TARGET Chrono::ChronoModels_vehicle)
  target_link_libraries(omp_chrono PRIVATE Chrono::ChronoModels_vehicle)
endif()
if(APPLE)
  # Apple Accelerate sparse solvers (used in place of Intel oneMKL Pardiso on Apple Silicon)
  target_link_libraries(omp_chrono PRIVATE "-framework Accelerate")
endif()
# Note: omp_chrono.h and omp_cantera.cpp do not currently annotate exported C API functions with a
# visibility macro (__attribute__((visibility("default")))), so CXX_VISIBILITY_PRESET must stay
# `default` on Unix until an OMP_EXPORT macro is added to the bridge headers/sources.
set_target_properties(omp_chrono PROPERTIES CXX_VISIBILITY_PRESET default)
if(APPLE)
  # room in the Mach-O headers for scripts/package.sh (install_name_tool: relative rpaths, @rpath ids)
  target_link_options(omp_chrono PRIVATE -Wl,-headerpad_max_install_names)
endif()
if(WIN32)
  # Export only the C API functions declared in omp_chrono.h via a generated module-definition (.def) file.
  # WINDOWS_EXPORT_ALL_SYMBOLS exports every internal C++ template instantiation (Eigen, Chrono, Sensor, OCCT)
  # and exceeds Windows' 65,535-symbol PE DLL export table limit (MSVC LNK1189).
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/omp_chrono.h" _omp_hdr)
  string(REGEX MATCHALL "omp_[A-Za-z0-9_]+[ \t\r\n]*\\(" _omp_raw "${_omp_hdr}")
  set(_omp_syms "")
  foreach(_m IN LISTS _omp_raw)
    string(REGEX REPLACE "[ \t\r\n]*\\($" "" _sym "${_m}")
    list(APPEND _omp_syms "${_sym}")
  endforeach()
  list(REMOVE_DUPLICATES _omp_syms)
  list(SORT _omp_syms)
  set(_omp_def_content "LIBRARY omp_chrono\nEXPORTS\n")
  foreach(_sym IN LISTS _omp_syms)
    string(APPEND _omp_def_content "  ${_sym}\n")
  endforeach()
  set(_omp_def "${CMAKE_CURRENT_BINARY_DIR}/omp_chrono.def")
  file(WRITE "${_omp_def}" "${_omp_def_content}")
  target_sources(omp_chrono PRIVATE "${_omp_def}")
endif()
# the data folder of this machine as a fallback for local builds; a package build (OMP_PACKAGE_BUILD, set by omp/build.rs for
# the dist profile) embeds no build-machine path
if(NOT OMP_PACKAGE_BUILD)
  target_compile_definitions(omp_chrono PRIVATE OMP_CHRONO_DATA="${CHRONO_DATA_DIR}")
endif()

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
  # Link only the OCCT toolkits actually used by omp_cad.cpp so unneeded toolkits (XCAF, V3d, HLR,
  # Offset, Feat, OCCT's FFmpeg/FreeImage/OpenVR third-party deps) are dropped from the final link.
  set(OMP_OCC_LIBS
    TKernel TKMath TKG2d TKG3d TKGeomBase TKBRep TKGeomAlgo TKTopAlgo
    TKShHealing TKPrim TKBO TKBool TKFillet TKMesh TKXSBase)
  if(OpenCASCADE_VERSION VERSION_GREATER_EQUAL "7.8")
    list(APPEND OMP_OCC_LIBS TKDESTEP TKDEIGES)
  else()
    list(APPEND OMP_OCC_LIBS TKSTEP TKSTEPBase TKSTEPAttr TKSTEP209 TKIGES)
  endif()
  target_link_libraries(omp_chrono PRIVATE ${OMP_OCC_LIBS})
  if(UNIX AND NOT APPLE)
    target_link_options(omp_chrono PRIVATE -Wl,--as-needed)
  elseif(APPLE)
    target_link_options(omp_chrono PRIVATE -Wl,-dead_strip_dylibs)
  endif()
else()
  message(STATUS "omp_chrono: OpenCASCADE not found, CAD (STEP / IGES) import disabled")
endif()

# Optional Cantera (kinetics, thermodynamics, transport, equilibrium, 0D reactors, 1D flames). OMP_CANTERA_DIR is the
# install prefix (include/cantera, lib/, share/cantera/data) of either
#   * scripts/fetch_cantera.sh: the PREBUILT conda-forge libcantera-devel (what CI uses). Its libcantera.a is built
#     against external fmt / yaml-cpp / SUNDIALS / HDF5 / BLAS, which are shared libraries of the same prefix (Windows:
#     cantera_shared.lib / cantera_shared.dll, where every DLL has a private symbol namespace anyway), or
#   * scripts/build_cantera.sh: a from-source build (static archive that already contains its bundled dependencies).
#
# Cantera lives in its own shared library (omp_cantera), not in omp_chrono: both use header-only C++
# libraries (Eigen, fmt, yaml-cpp) in different versions, and identically named template instantiations from
# the two sets of objects are merged by the linker when they share one image, which corrupts the heap. In a
# separate image with Cantera's static archive hidden (load_hidden / exclude-libs) the symbols stay private: this
# covers Cantera's Eigen (header-only, compiled into libcantera.a) and, for the from-source build, fmt / yaml-cpp.
# The prebuilt flavour links fmt / yaml-cpp as shared libraries: fmt is versioned (fmt::v12 inline namespace) and
# Chrono does not use it; yaml-cpp 0.8 is the version Chrono ships too (same soname, so one copy serves both).
add_library(omp_cantera SHARED omp_cantera.cpp)
target_compile_features(omp_cantera PRIVATE cxx_std_17)
# Cantera's headers include Eigen: same MPL-2.0-only setting as the Chrono build and omp_chrono (Cantera uses SparseLU only)
target_compile_definitions(omp_cantera PRIVATE EIGEN_MPL2_ONLY)
if(APPLE)
  target_link_options(omp_cantera PRIVATE -Wl,-headerpad_max_install_names)
endif()
if(WIN32)
  set_target_properties(omp_cantera PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
set(OMP_CANTERA_DIR "" CACHE PATH "Cantera install prefix (scripts/fetch_cantera.sh or scripts/build_cantera.sh; build/cantera)")
# Release packages must never ship the stub: OMP_REQUIRE_CANTERA=1 (option or environment variable, CI sets it) makes a
# missing or non-linking Cantera a configuration error that carries the compiler / linker output of every candidate.
option(OMP_REQUIRE_CANTERA "Fail the configuration instead of building the stub omp_cantera when Cantera is unusable" OFF)
if(DEFINED ENV{OMP_REQUIRE_CANTERA} AND NOT "$ENV{OMP_REQUIRE_CANTERA}" MATCHES "^(|0|OFF|FALSE|NO|off|false|no)$")
  set(OMP_REQUIRE_CANTERA ON)
endif()
function(omp_cantera_unavailable level reason)   # level: STATUS (nothing requested) or WARNING (Cantera present but unusable)
  if(OMP_REQUIRE_CANTERA)
    message(FATAL_ERROR "omp_cantera: OMP_REQUIRE_CANTERA is set, but Cantera cannot be used: ${reason}")
  else()
    message(${level} "omp_cantera: ${reason}\nCantera disabled (built-in gas model only)")
  endif()
endfunction()

set(OMP_CT_ROOT "")
foreach(_d "${OMP_CANTERA_DIR}" "${OMP_CANTERA_DIR}/Library")   # conda on Windows installs below Library/
  if(NOT OMP_CT_ROOT AND _d AND EXISTS "${_d}/include/cantera/base/ct_defs.h")
    set(OMP_CT_ROOT "${_d}")
  endif()
endforeach()
unset(OMP_CANTERA_LIB CACHE)   # no stale result of an earlier configuration
unset(OMP_CANTERA_LINK CACHE)
if(OMP_CT_ROOT)
  set(OMP_CT_DATA "${OMP_CT_ROOT}/share/cantera/data")
  if(NOT IS_DIRECTORY "${OMP_CT_DATA}")
    set(OMP_CT_DATA "${OMP_CT_ROOT}/../share/cantera/data")   # conda on Windows: <env>/Library/include, <env>/share
  endif()

  # Include directories: Cantera's headers include Eigen, fmt, yaml-cpp, SUNDIALS and HDF5 headers. The conda prefix
  # holds all of them (Eigen below include/eigen3); Eigen of the host (vcpkg, Homebrew, apt) is added as a fallback,
  # because the link check below is a separate project that does not see the include paths of Chrono's targets.
  set(_ct_inc "${OMP_CT_ROOT}/include")
  foreach(_e "${OMP_CT_ROOT}/include/eigen3")
    if(IS_DIRECTORY "${_e}")
      list(APPEND _ct_inc "${_e}")
    endif()
  endforeach()
  if(NOT TARGET Eigen3::Eigen)
    find_package(Eigen3 CONFIG QUIET)
  endif()
  if(TARGET Eigen3::Eigen)
    get_target_property(_eig Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    if(_eig)
      list(APPEND _ct_inc ${_eig})
    endif()
  endif()
  list(REMOVE_DUPLICATES _ct_inc)
  set(_ct_flags "")
  if(MSVC)
    # fmt wants UTF-8 sources, Cantera's headers test __cplusplus (MSVC reports 199711L without the switch)
    set(_ct_flags /utf-8 /Zc:__cplusplus /bigobj)
  endif()

  # Candidate libraries, tried in order until one links (the first that does is used):
  #   Linux / macOS  1. static libcantera.a, hidden, plus the shared dependencies of the same prefix
  #                  2. shared libcantera
  #   Windows        1. cantera_shared.lib (import library of cantera_shared.dll: only works when the DLL exports the C++ API)
  #                  2. static cantera.lib plus the import libraries of its dependencies from the same prefix
  set(_ct_cands "")
  unset(_ct_static CACHE)
  unset(_ct_shared CACHE)
  if(WIN32)
    find_library(_ct_shared NAMES cantera_shared PATHS "${OMP_CT_ROOT}/lib" NO_DEFAULT_PATH)
    find_library(_ct_static NAMES cantera PATHS "${OMP_CT_ROOT}/lib" NO_DEFAULT_PATH)
  else()
    find_library(_ct_shared NAMES libcantera.so libcantera.dylib PATHS "${OMP_CT_ROOT}/lib" "${OMP_CT_ROOT}/lib64" NO_DEFAULT_PATH)
    find_library(_ct_static NAMES libcantera.a PATHS "${OMP_CT_ROOT}/lib" "${OMP_CT_ROOT}/lib64" NO_DEFAULT_PATH)
  endif()
  # dependencies of the static archive (prebuilt flavour: shared libraries of the same prefix; the from-source
  # build has them inside the archive and finds none of these)
  set(_ct_deps "")
  if(_ct_static)
    foreach(_n sundials_cvodes sundials_idas sundials_nvecserial sundials_sunlinsollapackdense sundials_sunlinsollapackband
               sundials_core hdf5 fmt yaml-cpp|libyaml-cpp lapack|liblapack blas|libblas openblas|libopenblas)
      string(REPLACE "|" ";" _n "${_n}")   # alternative file names of one library
      unset(_ct_dep CACHE)
      find_library(_ct_dep NAMES ${_n} PATHS "${OMP_CT_ROOT}/lib" NO_DEFAULT_PATH)
      if(_ct_dep)
        list(APPEND _ct_deps "${_ct_dep}")
      endif()
    endforeach()
    unset(_ct_dep CACHE)
  endif()
  set(_ct_static_libs "")
  if(_ct_static)
    if(APPLE)
      list(APPEND _ct_static_libs "-Wl,-load_hidden,${_ct_static}" ${_ct_deps})
    else()
      list(APPEND _ct_static_libs "${_ct_static}" ${_ct_deps})
    endif()
    if(UNIX AND NOT APPLE)
      list(APPEND _ct_static_libs "-Wl,--exclude-libs,ALL" pthread dl)
    endif()
    if(APPLE AND NOT EXISTS "${OMP_CT_ROOT}/lib/libblas.dylib")
      list(APPEND _ct_static_libs "-framework Accelerate")   # from-source build: BLAS / LAPACK from the system
    endif()
  endif()
  set(_ct_shared_libs "")
  if(_ct_shared)
    set(_ct_shared_libs "${_ct_shared}")
    if(WIN32)
      # Cantera's headers instantiate fmt (CanteraError's format constructors call fmt::vformat / fmt::report_error)
      # in OUR object file, and cantera_shared.dll does not re-export fmt: link the import library of the same prefix
      # (fmt.dll is picked up by scripts/package.sh through the import table of omp_cantera.dll)
      unset(_ct_fmt CACHE)
      find_library(_ct_fmt NAMES fmt PATHS "${OMP_CT_ROOT}/lib" NO_DEFAULT_PATH)
      if(_ct_fmt)
        list(APPEND _ct_shared_libs "${_ct_fmt}")
      endif()
      unset(_ct_fmt CACHE)
    endif()
    if(UNIX AND NOT APPLE)
      list(APPEND _ct_shared_libs pthread dl)
    endif()
  endif()
  if(WIN32)
    if(_ct_shared)
      list(APPEND _ct_cands shared)
    endif()
    if(_ct_static)
      list(APPEND _ct_cands static)
    endif()
  else()
    if(_ct_static)
      list(APPEND _ct_cands static)
    endif()
    if(_ct_shared)
      list(APPEND _ct_cands shared)
    endif()
  endif()

  if(NOT _ct_cands)
    file(GLOB _ct_have "${OMP_CT_ROOT}/lib/*cantera*")
    omp_cantera_unavailable(WARNING "Cantera headers found in ${OMP_CT_ROOT} but no Cantera library (lib/: ${_ct_have})")
  else()
    # link check: a prebuilt archive compiled with a newer toolchain than the host's (libstdc++, libc++), a missing
    # dependency or a DLL that does not export the C++ API must disable Cantera (stub library) instead of breaking
    # the whole build - or, with OMP_REQUIRE_CANTERA, stop with the compiler / linker output
    set(_ct_src "${CMAKE_CURRENT_BINARY_DIR}/omp_cantera_check.cpp")
    file(WRITE "${_ct_src}" "
      #include \"cantera/base/global.h\"
      #include \"cantera/base/Solution.h\"
      #include \"cantera/thermo/ThermoPhase.h\"
      #include \"cantera/transport/Transport.h\"
      #include \"cantera/zerodim.h\"
      #include \"cantera/onedim.h\"
      int main() {
        auto s = Cantera::newSolution(\"h2o2.yaml\");
        return (int) Cantera::version().size() + (s ? (int) s->thermo()->nSpecies() : 0);
      }
    ")
    set(CMAKE_TRY_COMPILE_CONFIGURATION Release)   # multi-config generators: the libraries are /MD release builds
    set(_ct_report "")
    set(_ct_used "")
    foreach(_cand IN LISTS _ct_cands)
      set(_libs ${_ct_${_cand}_libs})
      unset(_ct_ok)
      unset(_ct_out)
      try_compile(_ct_ok "${CMAKE_CURRENT_BINARY_DIR}/ct_check_${_cand}"
        SOURCES "${_ct_src}"
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${_ct_inc}"
        COMPILE_DEFINITIONS ${_ct_flags}
        LINK_LIBRARIES ${_libs}
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OUTPUT_VARIABLE _ct_out)
      if(_ct_ok)
        set(_ct_used ${_cand})
        break()
      endif()
      string(LENGTH "${_ct_out}" _len)
      if(_len GREATER 6000)
        math(EXPR _from "${_len} - 6000")
        string(SUBSTRING "${_ct_out}" ${_from} -1 _ct_out)
      endif()
      string(APPEND _ct_report "\n---- candidate '${_cand}': ${_libs}\n${_ct_out}\n")
      message(STATUS "omp_cantera: candidate '${_cand}' does not link")
    endforeach()
    unset(CMAKE_TRY_COMPILE_CONFIGURATION)
    if(_ct_used)
      if(_ct_used STREQUAL "static")
        set(_ct_main "${_ct_static}")
      else()
        set(_ct_main "${_ct_shared}")
      endif()
      set(OMP_CANTERA_LIB "${_ct_main}" CACHE FILEPATH "Cantera library linked into omp_cantera" FORCE)
      set(OMP_CANTERA_LINK "${_ct_used}" CACHE STRING "how Cantera is linked (static / shared)" FORCE)
      message(STATUS "omp_chrono: Cantera found (${_ct_used}: ${_ct_main}), gas dynamics / chemistry enabled")
      target_compile_definitions(omp_cantera PRIVATE OMP_HAVE_CANTERA)
      if(NOT OMP_PACKAGE_BUILD)
        target_compile_definitions(omp_cantera PRIVATE OMP_CANTERA_DATA="${OMP_CT_DATA}")
      endif()
      target_include_directories(omp_cantera SYSTEM PRIVATE ${_ct_inc})
      if(_ct_flags)
        target_compile_options(omp_cantera PRIVATE ${_ct_flags})
      endif()
      target_link_libraries(omp_cantera PRIVATE ${_ct_${_ct_used}_libs})
    else()
      file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/omp_cantera_check.log" "${_ct_report}")
      omp_cantera_unavailable(WARNING "no candidate library in ${OMP_CT_ROOT} links with this toolchain (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}; output also in ${CMAKE_CURRENT_BINARY_DIR}/omp_cantera_check.log):\n${_ct_report}")
    endif()
  endif()
  unset(_ct_static CACHE)
  unset(_ct_shared CACHE)
else()
  omp_cantera_unavailable(STATUS "Cantera not found (OMP_CANTERA_DIR='${OMP_CANTERA_DIR}'; scripts/fetch_cantera.sh or scripts/build_cantera.sh)")
endif()
