# Builds the omp-fluidx3d helper executables (protocol: PROTOCOL.md) from the FluidX3D sources (git submodule
# fluidx3d/) and omp_fluidx3d.cpp, which replaces FluidX3D's main.cpp and setup.cpp.
#
# FluidX3D selects its physics at compile time in src/defines.hpp. Every variant gets its own copy of fluidx3d/src
# below the build directory with a generated defines.hpp: an ALTERED build configuration, marked as such at the top of
# the generated file. The other FluidX3D sources are copied unchanged (configure_file, so a submodule update triggers
# a new configure). A FluidX3D release that renames a configuration switch makes the configuration fail here instead
# of building a helper with a silently different configuration.
#
#   omp-fluidx3d-2d          D2Q9  FP32   VOLUME_FORCE FORCE_FIELD EQUILIBRIUM_BOUNDARIES MOVING_BOUNDARIES
#   omp-fluidx3d-2d-thermal  D2Q9  FP32   the same + TEMPERATURE
#   omp-fluidx3d-3d          D3Q19 FP16S  the same + SUBGRID
#   omp-fluidx3d-3d-thermal  D3Q19 FP16S  the same + SUBGRID + TEMPERATURE
#
# All: SRT, no GRAPHICS. Output: <build dir>/bin (scripts/build_fluidx3d.sh: build/fluidx3d/bin).
#
# OpenCL: the headers are FluidX3D's (src/OpenCL/include). Linking: macOS the OpenCL framework; Windows FluidX3D's
# OpenCL.lib, with OpenCL.dll delay-loaded so the helper starts (HELLO, DEVICES = 0) on machines without an OpenCL
# driver; Linux the system ICD loader (ocl-icd: libOpenCL.so.1) when found, else FluidX3D's bundled x86-64 libOpenCL.so.
cmake_minimum_required(VERSION 3.18) # file(CONFIGURE)
project(omp_fluidx3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>") # static C runtime: no MSVC DLLs to ship
endif()

get_filename_component(_omp_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(FLUIDX3D_DIR "${_omp_root}/fluidx3d" CACHE PATH "FluidX3D source tree (git submodule fluidx3d/)")
set(FX_SRC "${FLUIDX3D_DIR}/src")
if(NOT EXISTS "${FX_SRC}/lbm.cpp" OR NOT EXISTS "${FX_SRC}/defines.hpp")
  message(FATAL_ERROR "FluidX3D sources not found in ${FLUIDX3D_DIR}: git submodule update --init fluidx3d")
endif()

# FluidX3D version (reported by HELLO), from its console banner
file(STRINGS "${FX_SRC}/info.cpp" _fx_banner REGEX "FluidX3D Version [0-9.]+")
string(REGEX MATCH "FluidX3D Version ([0-9.]+)" _fx_match "${_fx_banner}")
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR "cannot read the FluidX3D version from ${FX_SRC}/info.cpp")
endif()
set(FLUIDX3D_VERSION "v${CMAKE_MATCH_1}")
message(STATUS "FluidX3D ${FLUIDX3D_VERSION} from ${FLUIDX3D_DIR}")

# ---- OpenCL ----------------------------------------------------------------------------------------------------------
set(FX_OPENCL_INCLUDE "${FX_SRC}/OpenCL/include")
if(APPLE)
  find_library(OMP_OPENCL_LIBRARY OpenCL REQUIRED)
elseif(WIN32)
  set(OMP_OPENCL_LIBRARY "${FX_SRC}/OpenCL/lib/OpenCL.lib" CACHE FILEPATH "OpenCL import library")
else()
  find_library(OMP_OPENCL_LIBRARY NAMES OpenCL libOpenCL.so.1)
  if(NOT OMP_OPENCL_LIBRARY)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      set(OMP_OPENCL_LIBRARY "${FX_SRC}/OpenCL/lib/libOpenCL.so" CACHE FILEPATH "OpenCL library" FORCE)
      message(STATUS "no system OpenCL ICD loader found: linking FluidX3D's bundled libOpenCL.so (install ocl-icd-opencl-dev)")
    else()
      message(FATAL_ERROR "no OpenCL ICD loader found: sudo apt install ocl-icd-opencl-dev")
    endif()
  endif()
endif()
message(STATUS "OpenCL: ${OMP_OPENCL_LIBRARY}")
find_package(Threads REQUIRED)

# ---- defines.hpp switches --------------------------------------------------------------------------------------------
# every build-configuration switch of the FluidX3D defines.hpp; the generated copy has exactly the listed ones enabled
set(FX_SWITCHES D2Q9 D3Q15 D3Q19 D3Q27 SRT TRT FP16S FP16C BENCHMARK VOLUME_FORCE FORCE_FIELD EQUILIBRIUM_BOUNDARIES
    MOVING_BOUNDARIES SURFACE TEMPERATURE SUBGRID PARTICLES INTERACTIVE_GRAPHICS INTERACTIVE_GRAPHICS_ASCII GRAPHICS)
set(FX_COMMON SRT VOLUME_FORCE FORCE_FIELD EQUILIBRIUM_BOUNDARIES MOVING_BOUNDARIES)

file(READ "${FX_SRC}/defines.hpp" FX_DEFINES_ORIG)
# only the configuration part (above the first "// ####" separator) is rewritten; below it FluidX3D derives
# dependent switches (TEMPERATURE -> VOLUME_FORCE, ...), which stays as it is
string(FIND "${FX_DEFINES_ORIG}" "// ####" _sep)
if(_sep LESS 0)
  message(FATAL_ERROR "unexpected ${FX_SRC}/defines.hpp layout (no \"// ####\" separator): check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(SUBSTRING "${FX_DEFINES_ORIG}" 0 ${_sep} FX_DEFINES_HEAD)
string(SUBSTRING "${FX_DEFINES_ORIG}" ${_sep} -1 FX_DEFINES_TAIL)
foreach(_s IN LISTS FX_SWITCHES)
  if(NOT FX_DEFINES_HEAD MATCHES "\n(//)?#define ${_s}[ \t\r\n]")
    message(FATAL_ERROR "FluidX3D defines.hpp has no switch ${_s}: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
  endif()
endforeach()

# sources copied into every variant (main.cpp and setup.cpp are replaced by omp_fluidx3d.cpp); kernel.cpp and lbm.cpp
# are ALTERED copies (below)
set(FX_CPP graphics.cpp info.cpp lodepng.cpp shapes.cpp)

# ---- altered force field -----------------------------------------------------------------------------------------------
# FluidX3D's update_force_field() sums 2·Σ f_i·c_i over all DDFs streamed into a solid cell. That is right for resting
# solids, but on moving ones the interior cells keep the momentum of the fluid they covered and the wall-velocity term
# of the bounce-back is missing, which gives a force along the body velocity (negative damping: a free body runs away).
# The altered kernel does the Galilean-invariant momentum exchange (Wen et al. 2014) over the links to fluid cells only:
#   F = Σ_links [ c_i·(f_in + f_out) − u_w·(f_in − f_out) ],  f_out = f_in − 6·w_i·(c_i·u_w)   (ρ_wall = 1 as in FluidX3D)
# with the shifted DDFs (f − w: the force of the gauge pressure). It reads the wall velocity u, which lbm.cpp passes as an
# extra argument.
file(READ "${FX_SRC}/kernel.cpp" FX_KERNEL_ORIG)
file(READ "${FX_SRC}/lbm.cpp" FX_LBM_ORIG)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${FX_SRC}/kernel.cpp" "${FX_SRC}/lbm.cpp")
string(REGEX MATCH "\\)\\+R\\(kernel void update_force_field\\([^\n]*\n([^\n]*\n)*\\} // update_force_field\\(\\)" FX_FF_ORIG "${FX_KERNEL_ORIG}")
if(NOT FX_FF_ORIG)
  message(FATAL_ERROR "update_force_field() not found in ${FX_SRC}/kernel.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(CONCAT FX_FF_NEW
  ")+R(kernel void update_force_field(const global fpxx* fi, const global uchar* flags, const ulong t, global float* F, const global float* u) { // ALTERED by OpenMultiPhysics: Galilean-invariant momentum exchange over the links to fluid cells (moving solids)\n"
  "\tconst uxx n = get_global_id(0); // n = x+(y+z*Ny)*Nx\n"
  "\tif(n>=(uxx)def_N||is_halo(n)) return; // don't execute update_force_field() on halo\n"
  "\tif((flags[n]&TYPE_BO)!=TYPE_S) return; // only continue for solid boundary cells\n"
  "\tuxx j[def_velocity_set]; // neighbor indices\n"
  "\tneighbors(n, j); // calculate neighbor indices\n"
  "\tfloat fhn[def_velocity_set]; // DDFs streaming into the cell (shifted: f-w)\n"
  "\tload_f(n, fhn, fi, j, t);\n"
  "\tconst float uwx=u[n], uwy=u[def_N+(ulong)n], uwz=u[2ul*def_N+(ulong)n]; // wall velocity\n"
  "\tfloat fx=0.0f, fy=0.0f, fz=0.0f;\n"
  "\tfor(uint i=1u; i<def_velocity_set; i++) {\n"
  "\t\tconst uint o = (i&1u) ? i+1u : i-1u; // fhn[i] streams in along c_i from the neighbor j[o] in direction -c_i\n"
  "\t\tif((flags[j[o]]&TYPE_BO)==TYPE_S) continue; // links to fluid (and equilibrium boundary) cells only\n"
  "\t\tconst float cx=(float)c(i), cy=(float)c(def_velocity_set+i), cz=(float)c(2u*def_velocity_set+i);\n"
  "\t\tconst float d = 6.0f*w(i)*(cx*uwx+cy*uwy+cz*uwz); // f_in-f_out of the moving wall\n"
  "\t\tconst float s = 2.0f*fhn[i]-d; // f_in+f_out (gauge)\n"
  "\t\tfx += cx*s-uwx*d; fy += cy*s-uwy*d; fz += cz*s-uwz*d;\n"
  "\t}\n"
  "\tstore3(F, n, (float3)(fx, fy, fz));\n"
  "} // update_force_field()")
string(REPLACE "${FX_FF_ORIG}" "${FX_FF_NEW}" FX_KERNEL_ALT "${FX_KERNEL_ORIG}")
# ---- altered buoyancy ------------------------------------------------------------------------------------------------
# With TEMPERATURE, FluidX3D applies the volume force f in full plus the Boussinesq term: f·(1 − β·(T − T_avg)). In a
# closed box the constant part only builds a hydrostatic pressure gradient, but the open far-field faces
# (equilibrium boundaries at ρ = 1) cannot hold one, and the whole column of fluid falls through the box. The altered
# kernel applies the buoyancy alone, −f·β·(T − T_avg) (pressures are then relative to the hydrostatic state).
foreach(_c x y z)
  set(_a "f${_c}n -= f${_c}*def_beta*(Tn-def_T_avg);")
  string(FIND "${FX_KERNEL_ALT}" "${_a}" _at)
  if(_at LESS 0)
    message(FATAL_ERROR "the buoyancy term '${_a}' was not found in ${FX_SRC}/kernel.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
  endif()
  string(REPLACE "${_a}" "f${_c}n -= f${_c}*(1.0f+def_beta*(Tn-def_T_avg)); // ALTERED by OpenMultiPhysics: buoyancy only" FX_KERNEL_ALT "${FX_KERNEL_ALT}")
endforeach()
set(FX_FF_KERNEL_LINE "kernel_update_force_field = Kernel(device, N, \"update_force_field\", fi, flags, t, F);")
string(FIND "${FX_LBM_ORIG}" "${FX_FF_KERNEL_LINE}" _ffk)
if(_ffk LESS 0)
  message(FATAL_ERROR "the update_force_field kernel setup was not found in ${FX_SRC}/lbm.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(REPLACE "${FX_FF_KERNEL_LINE}" "kernel_update_force_field = Kernel(device, N, \"update_force_field\", fi, flags, t, F, u); // ALTERED by OpenMultiPhysics: + wall velocity" FX_LBM_ALT "${FX_LBM_ORIG}")
# ---- altered moving bounce-back of the temperature DDFs ----------------------------------------------------------------
# FluidX3D bounces the temperature DDFs back on solid cells without a wall-velocity term, so a moving solid does not push
# the heat of the volume it sweeps: heat piles up ahead of it and is missing behind (the temperature field of a body moving
# at u_lat = 0.1 through fluid at a uniform temperature grew without bound). The altered kernels add the moving-wall term
# 2·w_i·T_w·(c_i·u_w)/c_s² = T_w·(c_i·u_w) (D3Q7: w_i = 1/8, c_s² = 1/4) to the temperature DDFs a cell next to a moving
# solid loads from it (stream_collide() and update_fields()), with T_w the temperature of that fluid cell as of the last
# update_fields() (the fluid at an adiabatic wall moves with it: uniform fluid stays uniform; a fixed reference T_w = 1
# made a sink of (T − 1)·u_w ahead of a body and a source behind it). The helper books the heat this adds beyond T_w = 1.
set(FX_G_LOAD "load_g(n, ghn, gi, j7, t); // perform streaming (part 2)")
string(FIND "${FX_KERNEL_ALT}" "${FX_G_LOAD}" _gl)
if(_gl LESS 0)
  message(FATAL_ERROR "'${FX_G_LOAD}' was not found in ${FX_SRC}/kernel.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(REPLACE "${FX_G_LOAD}" "${FX_G_LOAD}\n\t\tif(flagsn_bo==TYPE_MS) omp_moving_g(ghn, j7, u, flags, T[n]); // ALTERED by OpenMultiPhysics: moving-wall term" FX_KERNEL_ALT "${FX_KERNEL_ALT}")
set(FX_SC_ANCHOR ")+R(kernel void stream_collide)+\"(\"+R(")
string(FIND "${FX_KERNEL_ALT}" "${FX_SC_ANCHOR}" _sc)
if(_sc LESS 0)
  message(FATAL_ERROR "stream_collide() not found in ${FX_SRC}/kernel.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(CONCAT FX_MOVING_G
  ")+\"#ifdef TEMPERATURE\"+R(\n"
  ")+R(void omp_moving_g(float* ghn, const uxx* j7, const global float* u, const global uchar* flags, const float Tw) { // ALTERED by OpenMultiPhysics: moving-wall term of the temperature DDFs from moving solid neighbors (wall temperature Tw: that of the receiving fluid cell)\n"
  "\tfor(uint i=1u; i<7u; i++) {\n"
  "\t\tconst uxx s = j7[(i&1u) ? i+1u : i-1u]; // the cell the DDF comes from\n"
  "\t\tif((flags[s]&TYPE_BO)!=TYPE_S) continue;\n"
  "\t\tconst float us = i<3u ? u[s] : i<5u ? u[def_N+(ulong)s] : u[2ul*def_N+(ulong)s];\n"
  "\t\tghn[i] += (i&1u) ? Tw*us : -Tw*us; // T_w·(c_i·u_w)\n"
  "\t}\n"
  "}\n"
  ")+\"#endif\"+R( // TEMPERATURE\n")
string(REPLACE "${FX_SC_ANCHOR}" "${FX_MOVING_G}${FX_SC_ANCHOR}" FX_KERNEL_ALT "${FX_KERNEL_ALT}")
# immersed boundary kernels of OpenMultiPhysics (omp/cfd/omp_ibm.cl), spliced into the OpenCL C source before get_area()
set(FX_IBM_ANCHOR ")+R(uint get_area(const uint direction) {")
string(FIND "${FX_KERNEL_ALT}" "${FX_IBM_ANCHOR}" _ibm_at)
if(_ibm_at LESS 0)
  message(FATAL_ERROR "get_area() not found in ${FX_SRC}/kernel.cpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/omp_ibm.cl" FX_IBM_CL)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/omp_ibm.cl" "${FX_SRC}/lbm.hpp")
string(REPLACE "${FX_IBM_ANCHOR}" "${FX_IBM_CL}${FX_IBM_ANCHOR}" FX_KERNEL_ALT "${FX_KERNEL_ALT}")
# the DDFs of a domain are private in FluidX3D: an accessor for the immersed boundary kernels of the helper
file(READ "${FX_SRC}/lbm.hpp" FX_LBM_HPP_ORIG)
set(FX_DEV_LINE "	const Device& get_device() const { return device; }")
string(FIND "${FX_LBM_HPP_ORIG}" "${FX_DEV_LINE}" _dev_at)
if(_dev_at LESS 0)
  message(FATAL_ERROR "LBM_Domain::get_device() not found in ${FX_SRC}/lbm.hpp: check omp/cfd/CMakeLists.txt against the new FluidX3D release")
endif()
string(REPLACE "${FX_DEV_LINE}" "${FX_DEV_LINE}\n	Memory<fpxx>& omp_fi() { return fi; } // ALTERED by OpenMultiPhysics: DDFs for the immersed boundary kernels\n	Device& omp_device() { return device; } // ALTERED by OpenMultiPhysics\n	void omp_reset_caches() { t_last_update_fields = max_ulong;\n#ifdef FORCE_FIELD\n		t_last_force_field = max_ulong;\n#endif // FORCE_FIELD\n	} // ALTERED by OpenMultiPhysics: invalidate field/force caches after RESTORE\n#ifdef TEMPERATURE\n	Memory<fpxx>& omp_gi() { return gi; } // ALTERED by OpenMultiPhysics: thermal DDFs for the heat of fixed-temperature cells\n#endif // TEMPERATURE" FX_LBM_HPP_ALT "${FX_LBM_HPP_ORIG}")
set(FX_ALT_BANNER "// ALTERED FILE - generated by OpenMultiPhysics (omp/cfd/CMakeLists.txt) from FluidX3D ${FLUIDX3D_VERSION} src/@F@\n// (https://github.com/ProjectPhysX/FluidX3D, Copyright (c) Dr. Moritz Lehmann, license: fluidx3d/LICENSE.md):\n// the force field kernel update_force_field() is replaced (momentum exchange for moving solids), the temperature DDFs get a
// moving-wall term, the thermal volume
// force is the buoyancy alone (no hydrostatic part), immersed boundary kernels (omp/cfd/omp_ibm.cl) are added to the
// OpenCL C code and LBM_Domain has accessors for them. Not the original file.\n")
string(REPLACE "@F@" "kernel.cpp" _b "${FX_ALT_BANNER}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/altered/kernel.cpp" "${_b}${FX_KERNEL_ALT}")
string(REPLACE "@F@" "lbm.cpp" _b "${FX_ALT_BANNER}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/altered/lbm.cpp" "${_b}${FX_LBM_ALT}")
string(REPLACE "@F@" "lbm.hpp" _b "${FX_ALT_BANNER}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/altered/lbm.hpp" "${_b}${FX_LBM_HPP_ALT}")
file(GLOB FX_HPP RELATIVE "${FX_SRC}" "${FX_SRC}/*.hpp")
list(REMOVE_ITEM FX_HPP defines.hpp lbm.hpp)

set(OMP_FLUIDX3D_BIN_DIR "${CMAKE_BINARY_DIR}/bin" CACHE PATH "output directory of the helper executables")

function(omp_fluidx3d_variant name)
  set(_on ${ARGN})
  set(_dir "${CMAKE_CURRENT_BINARY_DIR}/variants/${name}/src")
  foreach(_f IN LISTS FX_CPP FX_HPP)
    configure_file("${FX_SRC}/${_f}" "${_dir}/${_f}" COPYONLY)
  endforeach()
  foreach(_f kernel.cpp lbm.cpp lbm.hpp)
    configure_file("${CMAKE_CURRENT_BINARY_DIR}/altered/${_f}" "${_dir}/${_f}" COPYONLY)
  endforeach()
  set(_head "${FX_DEFINES_HEAD}")
  foreach(_s IN LISTS FX_SWITCHES)
    string(REGEX REPLACE "\n(//)?#define ${_s}([ \t\r\n])" "\n//#define ${_s}\\2" _head "${_head}")
  endforeach()
  foreach(_s IN LISTS _on)
    string(REGEX REPLACE "\n//#define ${_s}([ \t\r\n])" "\n#define ${_s}\\1" _head "${_head}")
  endforeach()
  string(REPLACE ";" " " _on_txt "${_on}")
  set(_banner "// ALTERED FILE - generated by OpenMultiPhysics (omp/cfd/CMakeLists.txt), not the original FluidX3D defines.hpp.\n")
  string(APPEND _banner "// Build configuration of the helper ${name}, derived from FluidX3D ${FLUIDX3D_VERSION} src/defines.hpp\n")
  string(APPEND _banner "// (https://github.com/ProjectPhysX/FluidX3D, Copyright (c) Dr. Moritz Lehmann, license: fluidx3d/LICENSE.md):\n")
  string(APPEND _banner "// every configuration switch is commented out except: ${_on_txt}\n\n")
  file(CONFIGURE OUTPUT "${_dir}/defines.hpp" CONTENT "${_banner}${_head}${FX_DEFINES_TAIL}" @ONLY)

  set(_srcs "${CMAKE_CURRENT_SOURCE_DIR}/omp_fluidx3d.cpp")
  foreach(_f IN LISTS FX_CPP ITEMS kernel.cpp lbm.cpp)
    list(APPEND _srcs "${_dir}/${_f}")
  endforeach()
  add_executable(${name} ${_srcs})
  target_include_directories(${name} PRIVATE "${_dir}" "${FX_OPENCL_INCLUDE}")
  target_compile_definitions(${name} PRIVATE OMP_FLUIDX3D_VERSION="${FLUIDX3D_VERSION}")
  target_link_libraries(${name} PRIVATE "${OMP_OPENCL_LIBRARY}" Threads::Threads)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W0 /O2 /utf-8 /bigobj)
    target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(${name} PRIVATE delayimp)
    target_link_options(${name} PRIVATE "/DELAYLOAD:OpenCL.dll")
  else()
    target_compile_options(${name} PRIVATE -O2 -Wno-comment -w)
  endif()
  if(APPLE)
    target_link_options(${name} PRIVATE -Wl,-headerpad_max_install_names) # room for the package rpaths (package.sh)
  endif()
  # "$<0:>" keeps multi-config generators (Visual Studio) from adding a Release/ subdirectory
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${OMP_FLUIDX3D_BIN_DIR}$<0:>")
endfunction()

omp_fluidx3d_variant(omp-fluidx3d-2d          D2Q9  ${FX_COMMON})
omp_fluidx3d_variant(omp-fluidx3d-2d-thermal  D2Q9  ${FX_COMMON} TEMPERATURE)
omp_fluidx3d_variant(omp-fluidx3d-3d          D3Q19 FP16S ${FX_COMMON} SUBGRID)
omp_fluidx3d_variant(omp-fluidx3d-3d-thermal  D3Q19 FP16S ${FX_COMMON} SUBGRID TEMPERATURE)
