# Third-party software and acknowledgements

OpenMultiPhysics itself is licensed under the MIT License (file LICENSE-MIT) or the Apache License 2.0
(file LICENSE-APACHE), at your option. It builds on the software
listed here, which stays under its own licenses. The license texts are in the folder licenses/ (one
folder per component). A portable package additionally holds in licenses/ the license files collected
from the exact libraries it ships (licenses/bundled/), the licenses of all Rust crates
(licenses/rust/) and an inventory of its libraries with their sources and versions
(licenses/INVENTORY.txt). Which libraries a package contains depends on the platform.

## Simulation engines

* Project Chrono — multibody, finite element, vehicle, modal, peridynamics and multicore simulation.
  Copyright (c) 2014 and later, projectchrono.org. BSD 3-Clause License (licenses/chrono/).
  OpenMultiPhysics ships a modified version (https://github.com/OpenMultiPhysics/chrono, branch develop).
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
* CoolProp — coefficient data of the real-fluid property library (`omp-core/src/fluids/data.rs`, generated
  from CoolProp's `dev/fluids`, `dev/incompressible_liquids` and `dev/mixtures` (binary interaction
  parameters and departure functions) JSON files). The code implements the published equations of
  state in Rust; only the coefficients come from CoolProp's JSON fluid files (MIT License), and no
  CoolProp code is compiled in. Copyright (c) 2012-2018 Ian H. Bell and other CoolProp developers.
  MIT License (licenses/coolprop/). http://www.coolprop.org
  Cite: I. H. Bell, J. Wronski, S. Quoilin, V. Lemort, "Pure and Pseudo-pure Fluid Thermophysical
  Property Evaluation and the Open-Source Thermophysical Property Library CoolProp", Ind. Eng.
  Chem. Res. 53 (2014) 2498–2508.
* `omp-lbm` / CubeCL — lattice Boltzmann CFD (`lbm/`). `omp-lbm` is part of OpenMultiPhysics (MIT OR
  Apache-2.0) and executes GPU kernels through CubeCL (https://github.com/tracel-ai/cubecl, MIT OR
  Apache-2.0) on `wgpu` (Vulkan, Metal, DirectX 12; MIT OR Apache-2.0) and optional CUDA via
  `cudarc` (MIT OR Apache-2.0). Exact crate versions and license texts are listed in
  licenses/rust/RUST_CRATES.txt.
* `wgpu` in `omp-render` — the GPU sparse matrix-vector product and Krylov solvers of the continuum PDE toolkit
  (`omp-render/src/pde_gpu/`, policy in `omp-core/src/pde/gpu/`) run WGSL compute kernels through `wgpu` (https://github.com/gfx-rs/wgpu, MIT OR
  Apache-2.0, with its shader translator `naga`, MIT OR Apache-2.0) on Vulkan, Metal or DirectX 12, and
  block on device initialisation with `pollster` (Apache-2.0 OR MIT). The GPU drivers and graphics
  libraries are loaded from the user's system at run time and are not bundled.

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
* SEA-Stack — MIT License (licenses/seastack/), linked statically into the Chrono::FSI-TDPF library
  (hydrodynamics of floating bodies). Copyright (c) 2026 Simocean Ltd. and The National Laboratory of
  the Rockies (NLR). Source: chrono/src/chrono_thirdparty/SEA-Stack. Its own third-party notices are
  in licenses/seastack/THIRD_PARTY_NOTICES.txt. SEA-Stack's mooring module, which links MoorDyn (GNU
  GPL v3), is not built and not shipped: Chrono::FSI-TDPF compiles only SEA-Stack's core, infrastructure,
  hydro and hydro_io libraries, the Chrono builds pass `-DSEASTACK_ENABLE_MOORING=OFF`, and
  `scripts/package.sh` stops when MoorDyn is enabled in the Chrono build or found in a library.
* Chrono::FMI (FMI import; `libChrono_fmi`) compiles in the sources of
  chrono/src/chrono_thirdparty/fmu-forge and fast_matrix_market. Their license texts are in
  licenses/chrono-third-party/:
  * FMU Forge (BSD 3-Clause; Copyright (c) 2023 Project Chrono, Digital Dynamics Lab of the University of
    Parma and the Simulation Based Engineering Lab of the University of Wisconsin-Madison) and its FMUSim
    (BSD 2-Clause; Copyright (c) 2023 Modelica Association Project "FMI")
  * the FMI 2.0 and 3.0 standard headers (BSD 2-Clause; Copyright (c) 2008-2011 MODELISAR consortium,
    2012-2023 Modelica Association Project "FMI")
  * miniz-cpp (MIT; Copyright (c) 2014-2017 Thomas Fussell) with miniz v1.15 (public domain, Rich Geldreich),
    the `variant` header (Boost Software License 1.0), RapidXml (Boost or MIT), and `filesystem.hpp`
    (carries no license text)
  * fast_matrix_market (BSD 2-Clause; Copyright (C) 2020-2023 Adam Lugowski), which contains
    `task_thread_pool.hpp` (BSD 2-Clause, MIT or Boost Software License 1.0, at your option)
  * FlatBuffers (Apache License 2.0)
* Chrono::Sensor (`libChrono_sensor`, built by `scripts/build_chrono.sh`; Metal ray tracing on macOS, Vulkan
  ray tracing where the Vulkan SDK is available) uses stb (licenses/chrono-third-party/) and the operating
  system's graphics frameworks and Vulkan loader, which are not bundled. Its optional NVIDIA OptiX / CUDA
  backend (off by default), OpenVDB / NanoVDB and the GLFW / GLEW window support (compiled only when CMake
  finds those libraries) are not covered by the texts in licenses/: a package that includes their libraries
  is rejected by `scripts/collect_licenses.py --strict` until their license texts have been added.
* The Chrono build scripts (`scripts/build_chrono.sh`, the Chrono release workflow) and the C++ bridge compile
  Eigen with `EIGEN_MPL2_ONLY`; the Chrono libraries and the bridge use only its MPL-2.0 parts (sparse LU / QR with COLAMD ordering).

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

## Embedded CAD engine

* SolidCraft — the parametric CAD engine of the geometry editor (sketches, features, B-rep modeling, file
  import and export, the ribbon and sketch user interface) is the Rust library SolidCraft, compiled into `omp`
  from the git submodule `solidcraft/` (the crates `solidcraft-*`). The submodule is a modified copy of
  SolidCraft (https://github.com/tangency-labs/solidcraft, formerly github.com/bherbruck/solidcraft, which
  redirects there; upstream commit 6cadd4bc4ecbb1de6221fe4bfca0c13580e90b8d, version 0.66.0) kept at
  https://github.com/keonjoe/solidcraft-embedded; its
  MODIFICATIONS.md (licenses/solidcraft/) lists the changes. Copyright (c) 2026 SolidCraft contributors.
  MIT License or Apache License 2.0, at your option (licenses/solidcraft/LICENSE-MIT and
  LICENSE-APACHE). Its NOTICE, ATTRIBUTION.md and THIRD-PARTY-LICENSES.txt (the licenses of the
  dependencies of the whole SolidCraft workspace) are in licenses/solidcraft/. The SolidCraft name, logo,
  app icon and interface icon artwork are not under these licenses but under the SolidCraft Brand Licence
  (licenses/solidcraft/LICENSE-BRAND); OpenMultiPhysics ships none of that artwork and describes its
  editor as "based on SolidCraft". See also the trademark notice at the end of this file.
* solidcore — the geometry kernel of SolidCraft, vendored in `solidcraft/solidcore/` (crates `solidcore-*`).
  A Rust port (derivative work) of the SMLib and SM_API components of NVIDIA's USD BRep
  (https://github.com/NVIDIA-Omniverse/usd-brep). Apache License 2.0 only (licenses/solidcore/LICENSE),
  Copyright (c) 2026 The solidcore contributors. As Apache License 2.0 section 4(d) requires, its NOTICE is
  reproduced here and in licenses/solidcore/NOTICE:

  > This product is a Rust port (a derivative work) of the SMLib and SM_API components of USD BRep,
  > https://github.com/NVIDIA-Omniverse/usd-brep (v1.0.1, commit 3fd5b95), licensed under the Apache
  > License, Version 2.0. The upstream work carries the following notice: "USD BRep is Copyright (c)
  > 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. NVIDIA-authored portions of this
  > product are licensed under the Apache License, Version 2.0, except where otherwise noted." The
  > upstream SMLib and SM_API source files carry the SPDX header "SPDX-FileCopyrightText: Copyright (c)
  > 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0".
  > Modifications: the C++ sources were translated to Rust and restructured (arena topology, typed ids,
  > error values instead of status codes, explicit kernel state instead of a global context).

  Because solidcore is Apache-2.0 only, a binary that contains it is distributed under the terms of the
  Apache License 2.0 for that part; the choice between MIT and Apache-2.0 applies to the rest.
* cadmpeg — the readers for FreeCAD, Rhino, OpenUSD, IGES and STEP files are the cadmpeg crates
  (`cadmpeg-core`, `-ir`, `-container`, `-registry`, `-measure`, `-tessellate` and the `cadmpeg-codec-*`
  crates, https://github.com/cadmpeg/cadmpeg). Apache License 2.0 (licenses/cadmpeg/).
* Fonts of the sketch text tool, embedded in the executable (SIL Open Font License 1.1; the fonts are
  unmodified or subsetted and are not sold by themselves):
  * Liberation Sans Regular (`LiberationSans-Regular.ttf`). Digitized data copyright (c) 2010 Google
    Corporation with Reserved Font Arimo, Tinos and Cousine. Copyright (c) 2012 Red Hat, Inc. with
    Reserved Font Name Liberation. Licence text: licenses/solidcraft/OFL-LiberationSans.txt.
  * `SolidCraftDrawingSymbols.ttf`, a three-glyph subset (U+21A7, U+2334, U+2335) of Adwaita Mono, renamed.
    Copyright (c) 2016 The Inter Project Authors, (c) 2015-2025 Renzhi Li (aka. Belleve Invis),
    (c) 2025 Jamie Gravendeel, (c) 2025 Florian Müllner. Licence text:
    licenses/solidcraft/OFL-SolidCraftDrawingSymbols.txt.

## Math libraries and runtimes

* Intel oneAPI Math Kernel Library and Intel runtime libraries (Linux and Windows packages) —
  Copyright (c) Intel Corporation. Intel Simplified Software License (licenses/intel-mkl/). Binary
  redistribution only; reverse engineering and modification are not permitted for these files.
* OpenBLAS and LAPACK (BSD 3-Clause, licenses/openblas/)
* LLVM OpenMP runtime (Apache License 2.0 with LLVM exceptions, licenses/llvm-openmp/)
* GCC runtime libraries, Linux packages: libstdc++, libgcc_s, libgomp, libgfortran and libatomic (GNU
  GPL version 3 with the GCC Runtime Library Exception version 3.1, which permits distribution with
  independently licensed programs) and libquadmath (GNU LGPL 2.1 or later). This is the one documented
  exception to the rule that no GPL code is shipped: the libraries are dynamically linked, unmodified and
  replaceable, and `scripts/collect_licenses.py` accepts them by name only when the texts are present
  (licenses/gcc-runtime/GPL-3.0.txt, GCC-exception-3.1.txt, LGPL-2.1.txt; the distribution's own copyright
  files are in licenses/bundled/). Source: https://gcc.gnu.org/ (release sources and the source package of the
  distribution and version named in licenses/INVENTORY.txt).
* Microsoft Visual C++ runtime (Windows packages) — redistributable files of Microsoft Visual Studio,
  Copyright (c) Microsoft Corporation (licenses/msvc-runtime/)
* GPU compute drivers (Vulkan, Metal, DirectX 12, or NVIDIA CUDA) are provided by the host operating
  system / GPU driver and are not shipped.
* Intel Open Image Denoise (optional offline denoiser of the 3D renderer) — Copyright (c) Intel
  Corporation. Apache License 2.0. It is not part of the default package: `omp-cli oidn-install`
  downloads the unmodified release archive of https://github.com/RenderKit/oidn (version and SHA-256
  checksum fixed in `omp-render/src/oidn.rs`) into the user's settings folder, together with its
  license and its third-party notices (third-party-programs*.txt: oneTBB under Apache License 2.0
  and other components under BSD-style licenses or the Apache License 2.0 with LLVM exceptions;
  copied to `oidn/<version>/licenses/`), and the application loads it at run time. A package that bundles it holds the same texts in licenses/oidn/. The libraries are
  separate shared files and can be replaced. https://www.openimagedenoise.org
* Other system libraries of a Linux or macOS package: see licenses/INVENTORY.txt.

The libraries under the LGPL are separate shared libraries and may be replaced. Their source code is
available from the projects named above or from the distribution (Ubuntu, Homebrew, conda-forge) and
version listed in licenses/INVENTORY.txt; the maintainers will also provide it on request through the
project's issue tracker.

## Rust libraries and fonts

The executables are built from open source Rust crates under permissive licenses (mostly MIT or
Apache License 2.0), among them egui / eframe, egui_plot, rfd, serde, serde_json, image, rayon, faer
(MIT License — used for sparse linear algebra in circuit MNA and magnetics FEM/MMNA), flate2,
num-complex (MIT License — used for complex AC and time-harmonic phasor solvers), ureq, CubeCL,
wgpu and cudarc.
The 3D renderer (`omp-render/src/`) additionally uses `obvhs` (MIT License or Apache License 2.0; BVH
construction for the path tracer, https://github.com/DGriffin91/obvhs) and `exr` (BSD 3-Clause License;
OpenEXR image files with layers for the rendered albedo, normal, depth and field-value passes,
Copyright (c) Contributors to the OpenEXR Project and the exrs Project; https://github.com/johannesvollmer/exrs;
OpenEXR is a trademark and file format of the Academy Software Foundation, and this crate is not
affiliated with it). The renderer's shader buffers use `bytemuck` (Zlib License, Apache License 2.0 or
MIT License), and its colors and 2D points the egui crates `ecolor` and `emath` (MIT License or Apache
License 2.0).
User-code plugins (`omp-core/src/usercode/`) run in `wasmi` (MIT License or Apache License 2.0), a pure-Rust
WebAssembly interpreter; its WebAssembly parser and text-format crates (`wasmparser`, `wat`, `wast`) are
Apache License 2.0 with LLVM exceptions, or Apache License 2.0, or MIT License. The plugins themselves
(`.wasm`, `.wat` or native libraries) are the user's own code and carry the user's license.
`licenses/rust/` in a package lists every crate with its license text; in the repository run:
`python3 scripts/collect_licenses.py --rust-only --out <folder>`. The same script refuses any crate whose
SPDX license expression is not on its allowlist (MIT, Apache-2.0, BSD, ISC, Zlib, BSL-1.0, Unicode, CC0,
CDLA-Permissive-2.0, OFL, Ubuntu font, MPL-2.0 and similar permissive licenses; an `OR` needs one allowed
alternative, an `AND` needs all of them).

Crates with licenses other than MIT / Apache-2.0 (their texts and copyright holders are in
`licenses/rust/RUST_CRATES.txt` of a package and, for crates without a license file, in `licenses/spdx/`):

* MPL-2.0 (file-level copyleft; the crates are used unmodified, so the MPL applies to their own source
  files only): `smartstring` (https://github.com/bodil/smartstring, through `rhai`, the scripting language of
  the embedded CAD engine) and `buildid` (https://github.com/jmesmon/buildid, through CubeCL in `omp-lbm`).
  As the MPL requires, their source is available from https://crates.io/crates/smartstring and
  https://crates.io/crates/buildid at the versions named in `licenses/rust/RUST_CRATES.txt`, and from the
  repositories above. The MPL-2.0 text is in licenses/spdx/MPL-2.0.txt.
* BSD 3-Clause: `ed25519-dalek`, `curve25519-dalek` and `x25519-dalek` (https://github.com/dalek-cryptography/curve25519-dalek),
  `cx448` (https://github.com/dignifiedquire/cx448), `exr` and `lebe` (https://github.com/johannesvollmer/exrs),
  `sha1_smol` (https://github.com/mitsuhiko/sha1-smol), `tiny-skia` and `tiny-skia-path`
  (https://github.com/linebender/tiny-skia).
* `ring` (Apache License 2.0 and ISC; https://github.com/briansmith/ring, the cryptographic primitives of the TLS
  stack), `rumqttc` (Apache License 2.0, MQTT client; https://github.com/bytebeamio/rumqtt), `slotmap` (Zlib
  License; https://github.com/orlp/slotmap), `tiny-keccak` (CC0 1.0 Universal; public domain dedication),
  `fiat-crypto` (MIT License, Apache License 2.0 or BSD 1-Clause, at your option;
  https://github.com/mit-plv/fiat-crypto).
* `webpki-root-certs` (Community Data License Agreement Permissive 2.0, data derived from the Mozilla CA
  certificate store; https://github.com/rustls/webpki-roots; licenses/spdx/CDLA-Permissive-2.0.txt).
* `self_cell` is offered under Apache License 2.0 or GPL 2.0; OpenMultiPhysics uses it under the Apache License 2.0.

Zero GPLv3 or other copyleft source code or data is bundled in `omp` or its executables and libraries (`omp`,
`omp-cli`, `omp-mcp`, `omp-worker`, `omp-server`, `omp-stream`, `omp-lbm`, the FMU runtime `omp-fmu`, the
Python extension `pyomp` and the browser portal `omp-web`), apart from the file-level MPL-2.0 crates above and the
GCC runtime exception listed under "Math libraries and runtimes":

* All built-in power semiconductor (`el_mosfet`, `el_igbt`, `el_diode`), logic/analog MOSFET
  (`el_nmos`, `el_pmos`), BJT (`el_npn`, `el_pnp`), and magnetic core / permanent-magnet presets are
  generic values from open sources, cited in the code. Built-in material, magnetic-curve and device presets are generic class-level values rounded from textbook and open-literature sources (each preset cites its source in the code); soft-magnetic B-H curves are analytic Fröhlich–Kennelly-type fits, the BK7-type Sellmeier coefficients come from refractiveindex.info (CC0), and none is a reproduction of a manufacturer datasheet or catalog table.
* The `omp-device/v1` semiconductor JSON import schema (`omp-core/src/circuit/devices.rs`) is an open
  schema under MIT OR Apache-2.0.
* `scripts/import_tdb.py` is an optional, unbundled standalone user utility using only the Python
  standard library; it is not linked into or shipped inside `omp` binaries, imports no
  `transistordatabase` or GPL code, and converts a user's locally exported JSON file into
  `omp-device/v1` JSON on demand.

The path tracer's environment presets embed four equirectangular HDR images (1024 x 512, Radiance
`.hdr`) from Poly Haven (https://polyhaven.com), released under CC0 1.0 Universal (public domain
dedication; https://creativecommons.org/publicdomain/zero/1.0/), in `assets/hdri/`:
`studio_small_09` (Sergej Majboroda, https://polyhaven.com/a/studio_small_09),
`kloofendal_overcast_puresky` (Greg Zaal, https://polyhaven.com/a/kloofendal_overcast_puresky),
`qwantani_noon_puresky` (Greg Zaal, Jarod Guest, https://polyhaven.com/a/qwantani_noon_puresky) and
`industrial_workshop_foundry` (Dimitrios Savva, Jarod Guest,
https://polyhaven.com/a/industrial_workshop_foundry), downloaded as
`https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/<id>_1k.hdr`. CC0 asks for no attribution; it is
given here as a courtesy.

The user interface bundles Ubuntu Regular, Medium, and Bold (`omp/assets/fonts/Ubuntu-*.ttf`,
Copyright 2011 Canonical Ltd., Ubuntu Font Licence 1.0) and IBM Plex Mono Regular
(`omp/assets/fonts/IBMPlexMono-Regular.ttf`, Copyright 2017 IBM Corp., SIL Open Font License 1.1),
together with the fallback fonts bundled with egui: Ubuntu Light (Ubuntu Font Licence 1.0), Noto
Emoji (SIL Open Font License 1.1), Hack (MIT and Bitstream Vera licenses) and emoji-icon-font (MIT)
(licenses/fonts/).

## Graphics algorithms and colormaps

Texts in licenses/graphics/.

* Minimal AgX view transform (`omp-render/src/pt.rs`, `omp-render/src/shaders/denoise_final.wgsl`) — fit
  of Troy Sobotka's AgX by Benjamin Wrensch, "Minimal AgX". MIT License. Copyright (c) 2024 Missing
  Deadlines (Benjamin Wrensch). The inset / outset matrices, EV bounds and the sixth-order contrast
  polynomial are from it (licenses/graphics/MIT-minimal-agx.txt).
* Ray Tracing Gems, chapter 6, "A Fast and Robust Method for Avoiding Self-Intersection" (C. Wächter and
  N. Binder, 2019) — the integer-ulp ray offset in `omp-render/src/shaders/pt_geom.wgsl`. Sample code under
  the MIT License, Copyright (c) 2019 NVIDIA Corporation (licenses/graphics/MIT-ray-tracing-gems.txt).
* Turbo colormap (`omp-render/src/geom/mod.rs`, `omp-core/src/io/gltf_export.rs`, `wbm/src/render.rs`) —
  polynomial approximation and sample colors by Anton Mikhailov, Google AI Blog 2019. Apache License
  2.0, Copyright 2019 Google LLC (LICENSE-APACHE; licenses/graphics/Apache-2.0-notices.txt).
* Viridis and Plasma colormaps (`omp-core/src/io/gltf_export.rs`, `wbm/src/render.rs`) — Stefan van der Walt and
  Nathaniel Smith (matplotlib, 2015). CC0 1.0 (licenses/graphics/CC0-1.0-notice.txt). The Cool-Warm
  diverging map follows K. Moreland, "Diverging Color Maps for Scientific Visualization", ISVC 2009.
* ColorBrewer RdBu diverging ramp (`wbm/src/render.rs`) — Cynthia A. Brewer and Mark Harrower, The
  Pennsylvania State University, https://colorbrewer2.org. Apache License 2.0
  (LICENSE-APACHE; licenses/graphics/Apache-2.0-notices.txt).

Data provenance: Psychoacoustics: Zwicker loudness tables (`omp-core/src/acoustics/psychoacoustics.rs`) from E. Zwicker,
H. Fastl, U. Widmann, K. Kurakata, S. Kuwano, S. Namba, J. Acoust. Soc. Jpn. (E) 12(1), 39-42 (1991),
doi:10.1250/ast.12.39. Numeric constants only.

## Methods, models and references

* Wave based method (acoustics): B. Pluymers, "Wave based modelling methods for steady-state
  vibro-acoustics", PhD thesis, KU Leuven, 2006; B. Bergen, "Wave based modelling techniques for
  unbounded acoustic problems", PhD thesis, KU Leuven, 2010.
* Circuit, semiconductor and drive models follow the approaches of PESLite
  (https://github.com/lonaparte/PESLite), transistordatabase
  (https://github.com/upb-lea/transistordatabase — methodology reference only; zero GPLv3 code or
  database files are bundled, with generic presets from open sources, `omp-device/v1` JSON import, and the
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
* Real-fluid properties (`omp::fluids`; the correlation of each fluid is the one CoolProp 8.1.0 uses):
  R. Span, "Multiparameter Equations of State" (Springer, 2000); equations of state: W. Wagner and
  A. Pruß, J. Phys. Chem. Ref. Data 31 (2002, IAPWS-95); R. Span and W. Wagner, J. Phys. Chem. Ref.
  Data 25 (1996, CO2); R. Tillner-Roth and H. D. Baehr, J. Phys. Chem. Ref. Data 23 (1994, R-134a);
  E. W. Lemmon, M. O. McLinden and W. Wagner, J. Chem. Eng. Data 54 (2009, propane); D. Bücker and
  W. Wagner, J. Phys. Chem. Ref. Data 35 (2006, isobutane); R. Tillner-Roth and A. Yokozeki, J. Phys.
  Chem. Ref. Data 26 (1997, R-32); E. W. Lemmon and R. Akasaka, Int. J. Thermophys. (2022, R-1234yf);
  M. Thol and E. W. Lemmon, Int. J. Thermophys. 37 (2016, R-1234ze(E)); K. Gao et al., J. Phys.
  Chem. Ref. Data (2023, ammonia); E. W. Lemmon, Int. J. Thermophys. 24 (2003, pseudo-pure R-410A);
  R. Akasaka and E. W. Lemmon, J. Phys. Chem. Ref. Data (2022, R-1233zd(E)); M. O. McLinden and
  R. Akasaka, J. Chem. Eng. Data (2020, R-1336mzz(Z)); E. W. Lemmon and R. Span, J. Chem. Eng. Data
  (2016, R-227ea); phase equilibrium solver: R. Akasaka, Int. J. Thermophys. 29 (2008). Mixtures
  (refrigerant blends): O. Kunz and W. Wagner, J. Chem. Eng. Data 57 (2012) 3032–3091 (GERG-2008
  multi-fluid model); binary parameters and departure functions: I. H. Bell and E. W. Lemmon, J. Chem.
  Eng. Data 61 (2016) 3752–3760; I. H. Bell, J. Phys. Chem. Ref. Data 51 (2022, R-1234yf/R-134a) and
  52 (2023, R-32 and R-1234ze(E)/R-227ea binaries); M. L. Michelsen and J. M. Mollerup,
  "Thermodynamic Models: Fundamentals & Computational Aspects", 2nd ed. (Tie-Line, 2007, fugacities
  and flash); L. Grunberg and A. H. Nissan, Nature 164 (1949, viscosity mixing rule). Transport: M. L. Huber et al., J. Phys. Chem. Ref. Data 38 (2009) and 41
  (2012, water); A. Laesecke and C. D. Muzny, J. Phys. Chem. Ref. Data 46 (2017) and M. L. Huber et
  al., J. Phys. Chem. Ref. Data 45 (2016, CO2); S. A. Monogenidou, M. J. Assael and M. L. Huber, J.
  Phys. Chem. Ref. Data 47 (2018, ammonia); E. Vogel et al., J. Phys. Chem. Ref. Data 27 (1998,
  propane viscosity); K. N. Marsh, R. A. Perkins and M. L. V. Ramires, J. Chem. Eng. Data 47 (2002,
  propane conductivity); E. Vogel et al., Int. J. Thermophys. 21 (2000) and R. A. Perkins, J. Chem.
  Eng. Data 47 (2002, isobutane); M. L. Huber, Int. J. Refrig. (2016, R-1234yf / R-1234ze(E)
  viscosity); R. A. Perkins and M. L. Huber, J. Chem. Eng. Data 56 (2011, HFO conductivity) and 62
  (2017, R-1233zd(E)); D. Velliadou et al., Int. J. Thermophys. (2022, R-32 viscosity); M. O.
  McLinden, S. A. Klein and R. A. Perkins, Int. J. Refrig. 23 (2000, R-134a conductivity); V. Geller
  et al. (2000, 2001, R-410A); M. L. Huber, A. Laesecke and R. A. Perkins, Ind. Eng. Chem. Res. 42
  (2003, extended corresponding states); I. H. Bell (Purdue conference 2016, residual-entropy
  scaling); G. A. Olchowy and J. V. Sengers, Int. J. Thermophys. 10 (1989, critical enhancement);
  T.-H. Chung et al., Ind. Eng. Chem. Res. 27 (1988); surface tension: A. Mulero, I. Cachadiña and
  M. I. Parra, J. Phys. Chem. Ref. Data 41 (2012) and 43 (2014), Y. Okada et al. (1999, R-410A), and
  B. E. Poling, J. M. Prausnitz and J. P. O'Connell, "The Properties of Gases and Liquids", 5th ed.
  (2001, Brock–Bird–Miller estimate); secondary fluids: Å. Melinder, "Properties of Secondary Working
  Fluids for Indirect Systems" (IIR, 2010).

Product and company names (Abaqus, Nastran, MATLAB, Simulink, SolidCraft, NVIDIA, Omniverse, CUDA,
OpenUSD, Khronos, glTF, Houdini, NI, LabVIEW, TDMS, ASAM, MDF, Tektronix, Keysight, Rigol, ParaView, Blender,
Anthropic, Claude, OpenAI, Codex, Cursor, Google, Antigravity, Kubernetes, Slurm, Modelica, and the vehicle
names in Chrono's vehicle models) are trademarks or registered trademarks of their owners. They are used for
identification only, for example to name a file format or an interface the software reads or writes. There is
no affiliation with, sponsorship by or endorsement from their owners. The names "OpenMultiPhysics" and "OMP"
are covered by TRADEMARKS.md.

SolidCraft: "SolidCraft" and its name, logo, app icon and icon artwork belong to the SolidCraft
maintainers (SolidCraft Brand Licence, licenses/solidcraft/LICENSE-BRAND). The CAD engine embedded in
OpenMultiPhysics is based on SolidCraft; it is a modified copy, is not an official SolidCraft release,
and is not affiliated with, sponsored by or endorsed by the SolidCraft maintainers.

Project Chrono vehicle data: the vehicle models and meshes of Chrono (data/vehicle) are named after
real vehicles, for example Gator, Unimog, G-Class, Polaris and HMMWV. Those names are trademarks of their
owners and are used only to identify the modeled vehicles; the models are generic simulation models that
the manufacturers have not endorsed or supplied.

FabKit SimReady OpenUSD factory assets (optional local cache fetched via `scripts/fetch_fabkit.sh` from
https://huggingface.co/datasets/alaaeldakrory/fabkit, https://fabkit.dev): licensed under the Creative
Commons Attribution 4.0 International License (CC BY 4.0; license text in `licenses/fabkit/LICENSE`).
Attribution: "FabKit". All brand names on FabKit models are fictional. When the local FabKit cache is
present, manufacturing demos load the downloaded OpenUSD SimReady rigid-body/joint hierarchies and meshes
and fall back to OpenMultiPhysics' built-in parametric geometry kit when offline.
