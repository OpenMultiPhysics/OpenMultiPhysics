# Third-party software and acknowledgements

OpenMultiPhysics itself is released under the MIT License (file LICENSE). It builds on the software
listed here, which stays under its own licenses. The license texts are in the folder licenses/ (one
folder per component). A portable package additionally holds in licenses/ the license files collected
from the exact libraries it ships (licenses/bundled/), the licenses of all Rust crates
(licenses/rust/) and an inventory of its libraries with their sources and versions
(licenses/INVENTORY.txt). Which libraries a package contains depends on the platform.

## Important: the CFD component is not free for every use

The programs lib/fluidx3d/omp-fluidx3d-* (the CFD components) contain FluidX3D, which is NOT open
source in the usual sense. Its license forbids commercial use, military use and training AI models on
its source code, and requires published binaries of altered versions to come with their source.
These terms apply to the helper programs and to anyone who uses them, in addition to the MIT license
of OpenMultiPhysics. For commercial or other excluded use, delete the folder lib/fluidx3d (the
application then runs without the CFD components) or obtain permission from the FluidX3D author.

## Simulation engines

* Project Chrono — multibody, finite element, vehicle, modal, peridynamics and multicore simulation.
  Copyright (c) 2014 and later, projectchrono.org. BSD 3-Clause License (licenses/chrono/).
  OpenMultiPhysics ships a modified version (https://github.com/keonjoe/chrono, branch develop).
  Several example models are ports of Chrono demo and benchmark programs, and the vehicle data in
  data/vehicle is Chrono's. https://projectchrono.org
  Cite: A. Tasora et al., "Chrono: An open source multi-physics dynamics engine", 2016.
* Cantera — thermodynamics, chemical kinetics, transport and the mechanism files in data/cantera.
  Copyright (c) California Institute of Technology, Sandia Corporation and the Cantera Developers.
  BSD 3-Clause License (licenses/cantera/). The chemistry examples follow Cantera's samples; two
  mechanisms (gri30, h2o2) are also embedded in the executables. Authors of individual reaction
  mechanisms are named in the mechanism files. https://cantera.org
  Cite: D. G. Goodwin, H. K. Moffat, I. Schoegl, R. L. Speth, B. W. Weber, "Cantera: An
  object-oriented software toolkit for chemical kinetics, thermodynamics, and transport processes".
* FluidX3D — lattice Boltzmann CFD. Copyright (c) 2022-2026 Dr. Moritz Lehmann. FluidX3D license:
  non-commercial and non-military use only (licenses/fluidx3d/LICENSE.md). The shipped helpers are an
  ALTERED version and are not the original FluidX3D software; their alterations are in omp/cfd/ of the
  OpenMultiPhysics repository (in a package: source/fluidx3d/).
  https://github.com/ProjectPhysX/FluidX3D — publications using it should cite the articles listed
  there. The helpers include LodePNG (zlib license, licenses/lodepng/) and are built with the Khronos
  OpenCL headers (Apache License 2.0, licenses/opencl-headers/).

## Components compiled into Project Chrono and Cantera

In licenses/chrono-third-party/, licenses/yaml-cpp/ and the folders named below.

* Bullet Physics (zlib license), HACD v2 (MIT; hull code: zlib-style), V-HACD (BSD 3-Clause),
  libstl (MIT), stb (MIT or public domain), tinyobjloader (MIT), RapidJSON (MIT and BSD 3-Clause),
  RapidXml (Boost or MIT), cxxopts (MIT)
* yaml-cpp (MIT)
* Eigen — Mozilla Public License 2.0 (licenses/eigen/). Source: https://gitlab.com/libeigen/eigen
* Spectra — Mozilla Public License 2.0 (licenses/spectra/). Source: https://github.com/yixuan/spectra
* NVIDIA Thrust — Apache License 2.0, parts under Boost and BSD licenses (licenses/thrust/).
  https://github.com/NVIDIA/thrust
* {fmt} (MIT, licenses/fmt/), SUNDIALS (BSD 3-Clause, licenses/sundials/), HighFive (Boost Software
  License 1.0, licenses/highfive/), HDF5 (BSD-style, licenses/hdf5/)

## CAD import

* Open CASCADE Technology (OCCT) — GNU Lesser General Public License 2.1 with the Open CASCADE
  exception (licenses/opencascade/). Copyright (c) OPEN CASCADE SAS. OpenMultiPhysics links it
  dynamically and does not modify it: the libraries in lib/occt can be replaced by your own build of a
  compatible version. Source code: https://github.com/Open-Cascade-SAS/OCCT (version: see
  licenses/INVENTORY.txt) or the source packages of the distribution named there.

Libraries that OpenCASCADE depends on (present as far as the platform's OpenCASCADE build needs them):

* FreeType — used under the FreeType License (licenses/freetype/). Portions of this software are
  copyright (c) 2026 The FreeType Project (www.freetype.org). All rights reserved.
* FreeImage — This software uses the FreeImage open source image library. See
  http://freeimage.sourceforge.net for details. FreeImage is used under the FreeImage Public License,
  version 1.0 (licenses/freeimage/).
* FFmpeg — This software uses libraries from the FFmpeg project (https://ffmpeg.org) under the
  LGPL version 2.1 or later (licenses/ffmpeg/). Windows packages ship the FFmpeg libraries of the
  official OCCT third-party archive, unmodified and replaceable; source: https://ffmpeg.org/releases/
  All packages also carry the stand-alone `ffmpeg` program in lib/ffmpeg (MP4 export), an LGPL build
  without GPL or nonfree components that the application starts as a separate process; its build and
  source are named in lib/ffmpeg/SOURCE.txt.
* oneTBB (Apache License 2.0, licenses/onetbb/), jemalloc (BSD 2-Clause, licenses/jemalloc/), OpenVR
  (BSD 3-Clause, licenses/openvr/), libpng (libpng license, licenses/libpng/), Brotli (MIT,
  licenses/brotli/)

## Math libraries and runtimes

* Intel oneAPI Math Kernel Library and Intel runtime libraries (Linux and Windows packages) —
  Copyright (c) Intel Corporation. Intel Simplified Software License (licenses/intel-mkl/). Binary
  redistribution only; reverse engineering and modification are not permitted for these files.
* OpenBLAS and LAPACK (BSD 3-Clause, licenses/openblas/)
* LLVM OpenMP runtime (Apache License 2.0 with LLVM exceptions, licenses/llvm-openmp/)
* GCC runtime libraries libstdc++, libgcc, libgomp, libgfortran (GPL 3 with the GCC Runtime Library
  Exception, which permits distribution with independently licensed programs) and libquadmath (LGPL),
  Linux packages (license files in licenses/bundled/)
* Microsoft Visual C++ runtime (Windows packages) — redistributable files of Microsoft Visual Studio,
  Copyright (c) Microsoft Corporation (licenses/msvc-runtime/)
* OpenCL ICD loader (Linux packages; license in licenses/bundled/). OpenCL drivers are not shipped.
* Other system libraries of a Linux or macOS package: see licenses/INVENTORY.txt.

The libraries under the LGPL are separate shared libraries and may be replaced. Their source code is
available from the projects named above or from the distribution (Ubuntu, Homebrew, conda-forge) and
version listed in licenses/INVENTORY.txt; the maintainers will also provide it on request through the
project's issue tracker.

## Rust libraries and fonts

The executables are built from open source Rust crates under permissive licenses (mostly MIT or
Apache License 2.0), among them egui / eframe, egui_plot, rfd, serde, serde_json, image, rayon, faer
(MIT License — used for sparse linear algebra in circuit MNA and magnetics FEM/MMNA), flate2,
num-complex (MIT License — used for complex AC and time-harmonic phasor solvers) and ureq.
`licenses/rust/` in a package lists every crate with its license text; in the repository run:
`python3 scripts/collect_licenses.py --rust-only --out <folder>`.

Zero GPLv3 or other copyleft source code or data is bundled in `omp` or its executables (`omp`,
`omp-cli`, `omp-mcp`):

* All built-in power semiconductor (`el_mosfet`, `el_igbt`, `el_diode`), logic/analog MOSFET
  (`el_nmos`, `el_pmos`), BJT (`el_npn`, `el_pnp`), and magnetic core / permanent-magnet presets are
  clean-room generic order-of-magnitude textbook parameters authored under OpenMultiPhysics's MIT
  License (not copied from manufacturer datasheets or third-party copyleft databases).
* The `omp-device/v1` semiconductor JSON import schema (`omp/src/circuit/devices.rs`) is an open
  MIT-licensed schema.
* `scripts/import_tdb.py` is an optional, unbundled standalone user utility using only the Python
  standard library; it is not linked into or shipped inside `omp` binaries, imports no
  `transistordatabase` or GPL code, and converts a user's locally exported JSON file into
  `omp-device/v1` JSON on demand.

The user interface uses the fonts bundled with egui: Ubuntu Light (Ubuntu Font Licence 1.0), Noto
Emoji (SIL Open Font License 1.1), Hack (MIT and Bitstream Vera licenses) and emoji-icon-font (MIT)
(licenses/fonts/).

## Methods, models and references

* Wave based method (acoustics): B. Pluymers, "Wave based modelling methods for steady-state
  vibro-acoustics", PhD thesis, KU Leuven, 2006; B. Bergen, "Wave based modelling techniques for
  unbounded acoustic problems", PhD thesis, KU Leuven, 2010.
* Circuit, semiconductor and drive models follow the approaches of PESLite
  (https://github.com/lonaparte/PESLite), transistordatabase
  (https://github.com/upb-lea/transistordatabase — methodology reference only; zero GPLv3 code or
  database files are bundled, with clean-room MIT presets, `omp-device/v1` JSON import, and the
  optional standalone `scripts/import_tdb.py` converter) and motulator
  (https://github.com/Aalto-Electric-Drives/motulator); the circuit calculators follow
  https://ajengineering.github.io/circuit-calcs/calc.html. Compact transistor models follow Enz,
  Krummenacher and Vittoz (EKV v2.6 MOSFET, Analog Integr. Circuits Signal Process. 8, 1995) and
  Gummel and Poon (Bell Syst. Tech. J. 49, 1970).
* Magnetics solvers and material/loss models: F. N. Fritsch and R. E. Carlson (1980, monotone PCHIP
  $B(H)$ interpolation); C. P. Steinmetz (1892) and K. Venkatachalam et al., PESC 2002 (iGSE);
  G. Bertotti, IEEE Trans. Magn. 24 (1988); D. C. Jiles and D. L. Atherton, J. Magn. Magn. Mater.
  61 (1986); A. Arkkio (1987, air-gap torque); J.-L. Coulomb and G. Meunier, IEEE Trans. Magn. 20
  (1984, virtual work); O. Biro and K. Preis, IEEE Trans. Magn. 25 (1989) and J. B. Manges and Z. J.
  Cendes, IEEE Trans. Magn. 31 (1995, tree-cotree gauge and $H(\mathrm{curl})$ $\mathbf{A}$–$V$
  edge elements); J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9 (2002, Biot–Savart straight
  segments).
* The Nami scooter example and its meshes are a port of https://github.com/keonjoe/Nami-Simulator
* Gas dynamics and engines: J. B. Heywood, "Internal Combustion Engine Fundamentals"; E. F. Toro,
  "Riemann Solvers and Numerical Methods for Fluid Dynamics"; Moore and Greitzer (compressor surge);
  Westbrook and Dryer (1981); M. L. Munjal, "Acoustics of Ducts and Mufflers".
* CFD forces, noise and heat transfer: Wen et al., J. Comput. Phys. 266 (2014); Gutin (1936) and
  Goldstein, "Aeroacoustics" (1976); Churchill and Bernstein (1977); Ranz and Marshall (1952);
  Churchill and Chu (1975). Battery decomposition kinetics: Hatchard et al., J. Electrochem. Soc. 148
  (2001).

All product and project names are the property of their owners. Their mention does not imply that
they endorse OpenMultiPhysics.
