//! Small-strain linear solid mechanics toolkit (pure Rust) for structural analyses that the Chrono
//! FEA bridge does not cover: mortar contact with multiphysics contact conductance, linear elastic
//! fracture mechanics and cohesive zones, periodic RVE homogenization, composite draping, short-fibre
//! micromechanics and cure kinetics, cyclic symmetry and submodeling.
//!
//! Core (2D plane stress / plane strain, 3D voxel hexahedra):
//! * [`mat`]: isotropic / orthotropic elastic tensors (Voigt order), plane reductions, small dense
//!   linear algebra.
//! * [`mesh2d`]: Q4 / Q8 quadrilateral meshes (tensor, blended O-grid and spider meshes with collapsed
//!   quarter-point crack-tip elements), boundary edges, merging.
//! * [`elem2d`]: isoparametric Q4 / Q8 shape functions, Gauss rules, element stiffness, mass and
//!   conduction matrices.
//! * [`solid2d`]: global assembly ([`solid2d::Solid2d`], [`solid2d::Conduction2d`]), edge loads,
//!   Dirichlet elimination, stress recovery.
//!
//! Features (roadmap items `G8`, `G10`, `G11`, `G12b`, `M4`, `M5`):
//! * [`contact`] (`G8`): 2D segment-to-segment mortar contact (standard or dual Lagrange multipliers),
//!   frictionless, Coulomb friction and tied (bonded) interfaces solved by a primal-dual active set
//!   (semi-smooth Newton) method; thermal (`TCC`) and electrical (`ECC`) contact conductance between
//!   non-matching meshes; frictional heating split between the bodies.
//! * [`fracture`] (`G10`): domain J-integral and interaction integral for K_I / K_II with collapsed
//!   quarter-point Q8 crack-tip rosettes.
//! * [`czm`] (`G10`): bilinear mixed-mode cohesive interface elements, a displacement-controlled
//!   Newton solver (optional viscous regularization) and a dissipation-based arc-length solver.
//! * [`rve`] (`G11`): periodic (master–slave) voxel RVE homogenization of the elastic tensor and the
//!   thermal conductivity.
//! * [`micromech`] (`G11`, `G12b`): Eshelby tensor, Mori–Tanaka, Halpin–Tsai, rule of mixtures,
//!   exact layered (Backus) averaging, Advani–Tucker orientation averaging and closures, Folgar–Tucker.
//! * [`cure`] (`G12b`): Kamal–Sourour cure kinetics, DiBenedetto glass transition, cure-dependent
//!   modulus and chemical shrinkage.
//! * [`drape`] (`G12b`): kinematic fishnet (pin-jointed net) draping on triangulated surfaces, fibre
//!   angles per element and draped laminates for `crate::comp` CLT.
//! * [`cyclic`] (`M4`): cyclic-symmetry sector modal analysis per nodal diameter.
//! * [`submodel`] (`M5`): cut-boundary displacement interpolation from a coarse global solution.
//!
//! [`model`]: the `solid_*` model components built on these (definitions, run hooks, model checks).

pub mod contact;
pub mod contact3d;
pub mod cure;
pub mod cyclic;
pub mod czm;
pub mod drape;
pub mod elem2d;
pub mod fracture;
pub mod mat;
pub mod mesh2d;
pub mod micromech;
pub mod model;
pub mod rve;
pub mod solid2d;
pub mod submodel;

pub use contact3d::{BondedContact3D, ContactFace3d};
pub use mat::{D2, PlaneKind};
pub use mesh2d::{Edge, ElemKind, Mesh2d};
pub use solid2d::{Conduction2d, Solid2d};
