//! Sequential 3D geometric ray-tracing for STOP (Structural-Thermal-Optical Performance).
//!
//! References:
//! - Born, M. & Wolf, E., *Principles of Optics*, 7th ed., Cambridge University Press (1999).
//! - Malitson, I. H., "Interspecimen comparison of the refractive index of fused silica",
//!   J. Opt. Soc. Am. 55(10), 1205-1209 (1965).
//! - Malitson, I. H., "A redetermination of some optical properties of calcium fluoride",
//!   Appl. Opt. 2(11), 1103-1107 (1963).
//! - Tatian, B., "Fitting refractive-index data with the Sellmeier dispersion formula",
//!   Appl. Opt. 23(24), 4477-4485 (1984).
//! - Ghosh, G., *Handbook of Thermo-Optic Coefficients of Optical Materials with Applications*,
//!   Academic Press (1998).

use std::f64::consts::PI;

/// Optical glass / crystal dispersion & thermo-optic properties.
#[derive(Debug, Clone, PartialEq)]
pub enum OpticalMaterial {
    /// Vacuum (`n = 1.0`).
    Vacuum,
    /// Standard dry air at 293.15 K (`n_0 = 1.000277`).
    Air,
    /// Borosilicate crown glass N-BK7 (standard open Sellmeier fit, `dn/dT = 3.0e-6 K^-1`).
    Bk7,
    /// UV-grade fused silica SiO2 (Malitson 1965, `dn/dT = 1.0e-5 K^-1`).
    FusedSilica,
    /// Calcium fluoride CaF2 (Malitson 1963, `dn/dT = -1.06e-5 K^-1`).
    CaF2,
    /// CVD Zinc Selenide ZnSe for LWIR (Tatian 1984 / open IR fit, `dn/dT = 6.1e-5 K^-1`).
    ZnSe,
    /// Custom 3-term Sellmeier medium with linear `dn/dT` and CTE.
    CustomSellmeier {
        b: [f64; 3],
        c_um2: [f64; 3],
        dn_dt: f64,
        cte: f64,
        t_ref_k: f64,
    },
    /// Constant-index medium at `t_ref_k` with linear `dn/dT`.
    Constant {
        n_ref: f64,
        dn_dt: f64,
        cte: f64,
        t_ref_k: f64,
    },
}

impl OpticalMaterial {
    /// Linear thermal expansion coefficient alpha (1/K).
    pub fn cte(&self) -> f64 {
        match self {
            OpticalMaterial::Vacuum | OpticalMaterial::Air => 0.0,
            OpticalMaterial::Bk7 => 7.1e-6,
            OpticalMaterial::FusedSilica => 0.55e-6,
            OpticalMaterial::CaF2 => 18.85e-6,
            OpticalMaterial::ZnSe => 7.1e-6,
            OpticalMaterial::CustomSellmeier { cte, .. } => *cte,
            OpticalMaterial::Constant { cte, .. } => *cte,
        }
    }

    /// Reference temperature (K).
    pub fn t_ref_k(&self) -> f64 {
        match self {
            OpticalMaterial::CustomSellmeier { t_ref_k, .. }
            | OpticalMaterial::Constant { t_ref_k, .. } => *t_ref_k,
            _ => 293.15,
        }
    }

    /// Thermo-optic derivative `dn/dT` (1/K).
    pub fn dn_dt(&self) -> f64 {
        match self {
            OpticalMaterial::Vacuum => 0.0,
            OpticalMaterial::Air => -9.2e-7,
            OpticalMaterial::Bk7 => 3.0e-6,
            OpticalMaterial::FusedSilica => 1.0e-5,
            OpticalMaterial::CaF2 => -1.06e-5,
            OpticalMaterial::ZnSe => 6.1e-5,
            OpticalMaterial::CustomSellmeier { dn_dt, .. }
            | OpticalMaterial::Constant { dn_dt, .. } => *dn_dt,
        }
    }

    /// Refractive index `n(lambda, T)` for wavelength in meters and temperature in Kelvin.
    pub fn refractive_index(&self, wavelength_m: f64, temp_k: f64) -> f64 {
        let lam_um = (wavelength_m * 1e6).max(1e-6);
        let l2 = lam_um * lam_um;
        let sellmeier = |b: [f64; 3], c: [f64; 3]| -> f64 {
            let mut n2_minus_1 = 0.0;
            for i in 0..3 {
                n2_minus_1 += b[i] * l2 / (l2 - c[i]);
            }
            (1.0 + n2_minus_1).max(1.0).sqrt()
        };
        let n0 = match self {
            OpticalMaterial::Vacuum => 1.0,
            OpticalMaterial::Air => 1.000277,
            OpticalMaterial::Bk7 => sellmeier(
                [1.03961212, 0.231792344, 1.01046945],
                [0.00600069867, 0.0200179144, 103.560653],
            ),
            OpticalMaterial::FusedSilica => sellmeier(
                [0.6961663, 0.4079426, 0.8974794],
                [0.00467914826, 0.0135120631, 97.9340025],
            ),
            OpticalMaterial::CaF2 => sellmeier(
                [0.5675888, 0.4710914, 3.8484723],
                [0.00252643, 0.01007833, 1200.5560],
            ),
            OpticalMaterial::ZnSe => sellmeier(
                [4.45813734, 0.467216334, 2.89566290],
                [0.0403288818, 0.141913066, 2219.99499],
            ),
            OpticalMaterial::CustomSellmeier { b, c_um2, .. } => sellmeier(*b, *c_um2),
            OpticalMaterial::Constant { n_ref, .. } => *n_ref,
        };
        n0 + self.dn_dt() * (temp_k - self.t_ref_k())
    }
}

/// Bilinearly interpolated thermo-elastic finite-element surface sag perturbation `dz(x, y)`.
#[derive(Debug, Clone)]
pub struct FeSagGrid {
    pub nx: usize,
    pub ny: usize,
    pub half_width_x: f64,
    pub half_width_y: f64,
    /// Row-major `dz[j * nx + i]` displacement along optical axis +z (m).
    pub dz: Vec<f64>,
}

impl FeSagGrid {
    /// Creates a new FE sag grid covering `[-half_width_x, half_width_x] x [-half_width_y, half_width_y]`.
    pub fn new(
        nx: usize,
        ny: usize,
        half_width_x: f64,
        half_width_y: f64,
        dz: Vec<f64>,
    ) -> Result<Self, String> {
        if nx < 2 || ny < 2 {
            return Err("FeSagGrid requires nx >= 2 and ny >= 2".into());
        }
        if dz.len() != nx * ny {
            return Err(format!(
                "FeSagGrid dz len {} does not match nx*ny={}",
                dz.len(),
                nx * ny
            ));
        }
        Ok(Self {
            nx,
            ny,
            half_width_x,
            half_width_y,
            dz,
        })
    }

    /// Evaluates `(dz, d(dz)/dx, d(dz)/dy)` using bilinear interpolation.
    pub fn eval_with_grad(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let dx = (2.0 * self.half_width_x) / (self.nx - 1) as f64;
        let dy = (2.0 * self.half_width_y) / (self.ny - 1) as f64;
        let u = ((x + self.half_width_x) / dx).clamp(0.0, (self.nx - 1) as f64 - 1e-12);
        let v = ((y + self.half_width_y) / dy).clamp(0.0, (self.ny - 1) as f64 - 1e-12);
        let i = (u.floor() as usize).min(self.nx - 2);
        let j = (v.floor() as usize).min(self.ny - 2);
        let tx = u - i as f64;
        let ty = v - j as f64;
        let f00 = self.dz[j * self.nx + i];
        let f10 = self.dz[j * self.nx + i + 1];
        let f01 = self.dz[(j + 1) * self.nx + i];
        let f11 = self.dz[(j + 1) * self.nx + i + 1];
        let val = (1.0 - tx) * (1.0 - ty) * f00
            + tx * (1.0 - ty) * f10
            + (1.0 - tx) * ty * f01
            + tx * ty * f11;
        let dfdx = ((1.0 - ty) * (f10 - f00) + ty * (f11 - f01)) / dx;
        let dfdy = ((1.0 - tx) * (f01 - f00) + tx * (f11 - f10)) / dy;
        (val, dfdx, dfdy)
    }
}

/// Surface geometry equation `z_sag(x, y)` relative to vertex plane.
#[derive(Debug, Clone)]
pub enum SurfaceShape {
    Plane,
    ConicAsphere {
        /// Vertex curvature `c = 1 / R` (1/m; `0.0` is flat).
        curvature: f64,
        /// Conic constant `k` (`0` = sphere, `-1` = paraboloid, `< -1` = hyperboloid).
        conic: f64,
        /// Even aspheric polynomial coefficients `A4 r^4 + A6 r^6 + A8 r^8`.
        a4: f64,
        a6: f64,
        a8: f64,
    },
    Deformed {
        base: Box<SurfaceShape>,
        /// Rigid-body tip/tilt about x and y (rad): adds `tilt_x * y - tilt_y * x` to sag.
        tilt_x_rad: f64,
        tilt_y_rad: f64,
        /// Optional FE displacement sag field.
        fe_sag: Option<FeSagGrid>,
    },
}

impl SurfaceShape {
    /// Sphere with radius `radius_m` (`f64::INFINITY` or `0.0` -> plane).
    pub fn sphere(radius_m: f64) -> Self {
        if !radius_m.is_finite() || radius_m == 0.0 {
            Self::Plane
        } else {
            Self::ConicAsphere {
                curvature: 1.0 / radius_m,
                conic: 0.0,
                a4: 0.0,
                a6: 0.0,
                a8: 0.0,
            }
        }
    }

    /// Paraxial vertex curvature `c = 1/R` (1/m).
    pub fn vertex_curvature(&self) -> f64 {
        match self {
            SurfaceShape::Plane => 0.0,
            SurfaceShape::ConicAsphere { curvature, .. } => *curvature,
            SurfaceShape::Deformed { base, .. } => base.vertex_curvature(),
        }
    }

    /// Scales shape isotropically by thermal expansion factor `scale = 1 + alpha * dT`.
    pub fn scaled_by(&self, scale: f64) -> Self {
        match self {
            SurfaceShape::Plane => SurfaceShape::Plane,
            SurfaceShape::ConicAsphere {
                curvature,
                conic,
                a4,
                a6,
                a8,
            } => SurfaceShape::ConicAsphere {
                curvature: *curvature / scale,
                conic: *conic,
                a4: *a4 / scale.powi(3),
                a6: *a6 / scale.powi(5),
                a8: *a8 / scale.powi(7),
            },
            SurfaceShape::Deformed {
                base,
                tilt_x_rad,
                tilt_y_rad,
                fe_sag,
            } => SurfaceShape::Deformed {
                base: Box::new(base.scaled_by(scale)),
                tilt_x_rad: *tilt_x_rad,
                tilt_y_rad: *tilt_y_rad,
                fe_sag: fe_sag.clone(),
            },
        }
    }

    /// Evaluates `(z_sag, dz/dx, dz/dy)` at transverse `(x, y)` inside domain.
    pub fn sag_and_grad(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        match self {
            SurfaceShape::Plane => Some((0.0, 0.0, 0.0)),
            SurfaceShape::ConicAsphere {
                curvature: c,
                conic: k,
                a4,
                a6,
                a8,
            } => {
                let r2 = x * x + y * y;
                let disc = 1.0 - (1.0 + *k) * c * c * r2;
                if disc <= 1e-14 {
                    return None;
                }
                let s = disc.sqrt();
                let denom = 1.0 + s;
                let z = c * r2 / denom + r2 * r2 * (*a4 + r2 * (*a6 + r2 * *a8));
                // dz/d(r^2) = c / (2 * sqrt(disc)) + 2*a4*r^2 + 3*a6*r^4 + 4*a8*r^6
                let dz_dr2 = 0.5 * c / s + r2 * (2.0 * *a4 + r2 * (3.0 * *a6 + 4.0 * *a8 * r2));
                Some((z, 2.0 * x * dz_dr2, 2.0 * y * dz_dr2))
            }
            SurfaceShape::Deformed {
                base,
                tilt_x_rad,
                tilt_y_rad,
                fe_sag,
            } => {
                let (zb, gx, gy) = base.sag_and_grad(x, y)?;
                let mut z = zb + tilt_x_rad * y - tilt_y_rad * x;
                let mut dgx = gx - tilt_y_rad;
                let mut dgy = gy + tilt_x_rad;
                if let Some(grid) = fe_sag {
                    let (fe_z, fe_gx, fe_gy) = grid.eval_with_grad(x, y);
                    z += fe_z;
                    dgx += fe_gx;
                    dgy += fe_gy;
                }
                Some((z, dgx, dgy))
            }
        }
    }
}

/// Ray interaction type at an optical surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceInteraction {
    /// Refract according to Snell's law into `material_after`.
    Refract,
    /// Reflect off surface (mirror) back into incoming medium (`n` unchanged, axial propagation reverses).
    Reflect,
    /// Virtual aperture stop (passes straight through while enforcing `semi_diameter`).
    Stop,
    /// Image / detector plane (terminal recording plane).
    Image,
}

/// One optical surface along the sequential system.
#[derive(Debug, Clone)]
pub struct OpticalSurface {
    pub name: String,
    /// Nominal vertex coordinate along optical axis z (m).
    pub z_vertex: f64,
    /// Clear aperture semi-diameter (m).
    pub semi_diameter: f64,
    /// Surface geometry relative to `z_vertex`.
    pub shape: SurfaceShape,
    /// Optical interaction kind.
    pub interaction: SurfaceInteraction,
    /// Medium immediately following the surface along ray propagation path.
    pub material_after: OpticalMaterial,
    /// Mechanical/glass linear CTE applied to surface curvature & aperture under uniform `dT`.
    pub cte: f64,
}

impl OpticalSurface {
    /// Convenience constructor for a refractive spherical surface.
    pub fn spherical_refract(
        name: impl Into<String>,
        z_vertex: f64,
        radius_m: f64,
        semi_diameter: f64,
        material_after: OpticalMaterial,
    ) -> Self {
        let cte = material_after.cte();
        Self {
            name: name.into(),
            z_vertex,
            semi_diameter,
            shape: SurfaceShape::sphere(radius_m),
            interaction: SurfaceInteraction::Refract,
            material_after,
            cte,
        }
    }

    /// Convenience constructor for a flat stop plane.
    pub fn aperture_stop(name: impl Into<String>, z_vertex: f64, semi_diameter: f64) -> Self {
        Self {
            name: name.into(),
            z_vertex,
            semi_diameter,
            shape: SurfaceShape::Plane,
            interaction: SurfaceInteraction::Stop,
            material_after: OpticalMaterial::Vacuum,
            cte: 0.0,
        }
    }

    /// Convenience constructor for an image plane.
    pub fn image_plane(name: impl Into<String>, z_vertex: f64, semi_diameter: f64) -> Self {
        Self {
            name: name.into(),
            z_vertex,
            semi_diameter,
            shape: SurfaceShape::Plane,
            interaction: SurfaceInteraction::Image,
            material_after: OpticalMaterial::Vacuum,
            cte: 0.0,
        }
    }
}

/// 3D geometric ray state.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub pos: [f64; 3],
    pub dir: [f64; 3],
    pub opl: f64,
    pub valid: bool,
}

impl Ray {
    pub fn new(pos: [f64; 3], dir: [f64; 3]) -> Self {
        let dir = normalize3(dir);
        Self {
            pos,
            dir,
            opl: 0.0,
            valid: true,
        }
    }
}

/// Record of tracing a single ray through an `OpticalSystem`.
#[derive(Debug, Clone)]
pub struct RayTraceRecord {
    pub final_ray: Ray,
    /// Hit positions `(x, y, z)` at each surface (in order).
    pub hits: Vec<[f64; 3]>,
    /// Refractive index in image space.
    pub image_index: f64,
}

/// Pupil sample returned by `OpticalSystem::trace_pupil_grid`.
#[derive(Debug, Clone, Copy)]
pub struct PupilSample {
    /// Normalized exit-pupil coordinates `(px, py)` with `px^2 + py^2 <= 1`.
    pub px: f64,
    pub py: f64,
    /// Ray intersection at image plane `(x, y, z)`.
    pub image_hit: [f64; 3],
    /// Optical path difference (m) relative to reference sphere centered at chief/reference image point.
    pub opd_m: f64,
    /// Wavefront error in waves (`opd_m / wavelength_m`) with piston optionally retained/subtracted.
    pub opd_waves: f64,
}

/// Summary of full-pupil STOP optical trace.
#[derive(Debug, Clone)]
pub struct PupilTraceResult {
    pub samples: Vec<PupilSample>,
    pub chief_hit: [f64; 3],
    pub centroid_xy: [f64; 2],
    /// RMS geometric spot radius (m) on the image plane around centroid.
    pub rms_spot_radius_m: f64,
    /// Piston-removed RMS wavefront error (m).
    pub rms_wfe_m: f64,
    /// Piston-removed RMS wavefront error (waves).
    pub rms_wfe_waves: f64,
    /// Peak-to-valley OPD (waves).
    pub pv_waves: f64,
    /// Effective focal length (m) from paraxial ABCD analysis.
    pub paraxial_efl_m: Option<f64>,
    /// Working F/# = EFL / (2 * stop_semi_diameter).
    pub f_number: Option<f64>,
}

/// Sequential 3D optical system.
#[derive(Debug, Clone)]
pub struct OpticalSystem {
    pub initial_material: OpticalMaterial,
    pub surfaces: Vec<OpticalSurface>,
}

impl OpticalSystem {
    pub fn new(initial_material: OpticalMaterial, surfaces: Vec<OpticalSurface>) -> Self {
        Self {
            initial_material,
            surfaces,
        }
    }

    /// Returns thermally displaced & expanded copy of the system for uniform structural/optical
    /// temperature delta `delta_t = temp_k - t_ref_k`, optional per-surface axial displacements `dz`,
    /// and optional FE sag perturbations.
    pub fn with_thermal_structural(
        &self,
        delta_t: f64,
        axial_displacements: &[f64],
        fe_sags: &[Option<FeSagGrid>],
        housing_cte: f64,
    ) -> Self {
        let z0 = self.surfaces.first().map(|s| s.z_vertex).unwrap_or(0.0);
        let surfaces = self
            .surfaces
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let mut out = s.clone();
                let thermal_z = z0 + (s.z_vertex - z0) * (1.0 + housing_cte * delta_t);
                let extra_dz = axial_displacements.get(idx).copied().unwrap_or(0.0);
                out.z_vertex = thermal_z + extra_dz;
                let scale = 1.0 + s.cte * delta_t;
                out.semi_diameter *= scale;
                let scaled_shape = s.shape.scaled_by(scale);
                if let Some(Some(grid)) = fe_sags.get(idx) {
                    out.shape = SurfaceShape::Deformed {
                        base: Box::new(scaled_shape),
                        tilt_x_rad: 0.0,
                        tilt_y_rad: 0.0,
                        fe_sag: Some(grid.clone()),
                    };
                } else {
                    out.shape = scaled_shape;
                }
                out
            })
            .collect();
        Self {
            initial_material: self.initial_material.clone(),
            surfaces,
        }
    }

    /// Computes exact paraxial `2x2` ABCD matrix, effective focal length `EFL`, and
    /// back focal distance from last optical power surface to image focal point.
    pub fn paraxial_efl_bfl(&self, wavelength_m: f64, temp_k: f64) -> Option<(f64, f64)> {
        // Matrix state [y, n*theta]^T (reduced angle convention, so M = [A B; C D] has det = 1).
        let mut a = 1.0;
        let mut b = 0.0;
        let mut c = 0.0;
        let mut d = 1.0;
        let mut n_cur = self.initial_material.refractive_index(wavelength_m, temp_k);
        let mut z_cur = self.surfaces.first()?.z_vertex;
        let mut dir_sign = 1.0_f64;

        for s in &self.surfaces {
            let dz = (s.z_vertex - z_cur) * dir_sign;
            // Transfer by reduced thickness t/n_cur: [1, dz/n; 0, 1] * M
            let t_red = dz / n_cur;
            a += t_red * c;
            b += t_red * d;
            z_cur = s.z_vertex;

            let curv = s.shape.vertex_curvature();
            match s.interaction {
                SurfaceInteraction::Stop | SurfaceInteraction::Image => {}
                SurfaceInteraction::Refract => {
                    let n_next = s.material_after.refractive_index(wavelength_m, temp_k);
                    let phi = (n_next - n_cur) * curv * dir_sign;
                    // Refraction: [1, 0; -phi, 1] * M
                    c -= phi * a;
                    d -= phi * b;
                    n_cur = n_next;
                }
                SurfaceInteraction::Reflect => {
                    // Mirror power phi = -2 * n_cur * curv * dir_sign (wait: for concave R<0 facing +z, phi > 0)
                    let phi = 2.0 * n_cur * (-curv * dir_sign);
                    c -= phi * a;
                    d -= phi * b;
                    dir_sign = -dir_sign;
                }
            }
        }
        if c.abs() < 1e-18 {
            return None;
        }
        let efl = -1.0 / c;
        let bfl = -a / c * n_cur;
        Some((efl, bfl))
    }

    /// Traces a single 3D ray through all surfaces sequentially.
    pub fn trace_ray(&self, mut ray: Ray, wavelength_m: f64, temp_k: f64) -> RayTraceRecord {
        let mut n_cur = self.initial_material.refractive_index(wavelength_m, temp_k);
        let mut hits = Vec::with_capacity(self.surfaces.len());

        for s in &self.surfaces {
            if !ray.valid {
                break;
            }
            let Some((t, hit, normal)) = intersect_surface(&ray, s) else {
                ray.valid = false;
                break;
            };
            let r2 = hit[0] * hit[0] + hit[1] * hit[1];
            if r2 > s.semi_diameter * s.semi_diameter * (1.0 + 1e-12) {
                ray.valid = false;
                break;
            }
            ray.opl += n_cur * t;
            ray.pos = hit;
            hits.push(hit);

            match s.interaction {
                SurfaceInteraction::Stop | SurfaceInteraction::Image => {}
                SurfaceInteraction::Reflect => {
                    let dn = dot3(ray.dir, normal);
                    ray.dir = normalize3([
                        ray.dir[0] - 2.0 * dn * normal[0],
                        ray.dir[1] - 2.0 * dn * normal[1],
                        ray.dir[2] - 2.0 * dn * normal[2],
                    ]);
                }
                SurfaceInteraction::Refract => {
                    let n_next = s.material_after.refractive_index(wavelength_m, temp_k);
                    let mut n_oriented = normal;
                    let mut cos_i = -dot3(ray.dir, n_oriented);
                    if cos_i < 0.0 {
                        n_oriented = [-normal[0], -normal[1], -normal[2]];
                        cos_i = -cos_i;
                    }
                    let mu = n_cur / n_next;
                    let sin2_t = mu * mu * (1.0 - cos_i * cos_i).max(0.0);
                    if sin2_t >= 1.0 {
                        ray.valid = false;
                        break;
                    }
                    let cos_t = (1.0 - sin2_t).sqrt();
                    let k = mu * cos_i - cos_t;
                    ray.dir = normalize3([
                        mu * ray.dir[0] + k * n_oriented[0],
                        mu * ray.dir[1] + k * n_oriented[1],
                        mu * ray.dir[2] + k * n_oriented[2],
                    ]);
                    n_cur = n_next;
                }
            }
        }

        RayTraceRecord {
            final_ray: ray,
            hits,
            image_index: n_cur,
        }
    }

    /// Traces a square-sampled circular pupil grid (normalized radius `px^2 + py^2 <= 1`)
    /// for a collimated beam with field angles `(theta_x, theta_y)` (rad) or finite source.
    ///
    /// Reference wavefront for collimated rays is a flat plane perpendicular to the initial
    /// chief ray direction passing through `(0, 0, z_start)` so tilted incident beams carry
    /// exact zero tilt OPD in the entrance pupil.
    pub fn trace_pupil_grid(
        &self,
        field_angle_rad: [f64; 2],
        wavelength_m: f64,
        temp_k: f64,
        n_grid: usize,
        stop_radius_override: Option<f64>,
    ) -> Result<PupilTraceResult, String> {
        if self.surfaces.is_empty() {
            return Err("OpticalSystem has no surfaces".into());
        }
        let stop_radius = stop_radius_override.unwrap_or_else(|| {
            self.surfaces
                .iter()
                .find(|s| s.interaction == SurfaceInteraction::Stop)
                .map(|s| s.semi_diameter)
                .unwrap_or(self.surfaces[0].semi_diameter)
        });
        let z_stop = self
            .surfaces
            .iter()
            .find(|s| s.interaction == SurfaceInteraction::Stop)
            .map(|s| s.z_vertex)
            .unwrap_or(self.surfaces[0].z_vertex);
        let z_first = self.surfaces[0].z_vertex;
        let z_launch = z_first - stop_radius.max(0.01);

        let dir0 = normalize3([
            field_angle_rad[0].sin(),
            field_angle_rad[1].sin(),
            (1.0 - field_angle_rad[0].sin().powi(2) - field_angle_rad[1].sin().powi(2))
                .max(1e-12)
                .sqrt(),
        ]);

        let launch_ray = |px: f64, py: f64| -> Ray {
            // Aim ray so it crosses z_stop at (px*R, py*R, z_stop) along dir0.
            let x_stop = px * stop_radius;
            let y_stop = py * stop_radius;
            let t_to_stop = (z_stop - z_launch) / dir0[2];
            let p_start = [
                x_stop - t_to_stop * dir0[0],
                y_stop - t_to_stop * dir0[1],
                z_launch,
            ];
            // Offset OPL to common wavefront plane passing through (0, 0, z_launch) normal to dir0.
            let n0 = self.initial_material.refractive_index(wavelength_m, temp_k);
            let mut r = Ray::new(p_start, dir0);
            r.opl = n0 * dot3(p_start, dir0) - n0 * z_launch * dir0[2];
            r
        };

        let chief = self.trace_ray(launch_ray(0.0, 0.0), wavelength_m, temp_k);
        if !chief.final_ray.valid {
            return Err("Chief ray was vignetted or failed intersection".into());
        }
        let chief_hit = chief.final_ray.pos;
        let chief_exit_dir = chief.final_ray.dir;

        // Reference sphere centered at chief_hit with large exit-pupil radius R_ref
        // oriented along -chief_exit_dir from chief_hit (in the paraxial exit pupil limit,
        // wait: using actual distance from last powered surface to image plane preserves defocus!).
        let z_exit_ref = self
            .surfaces
            .iter()
            .rev()
            .find(|s| s.interaction != SurfaceInteraction::Image)
            .map(|s| s.z_vertex)
            .unwrap_or(z_first);
        let r_ref = (chief_hit[2] - z_exit_ref).abs().max(stop_radius * 2.0);
        // Project reference sphere center P_ref = chief_hit; sphere passes through
        // P_ref - r_ref * chief_exit_dir (approximate exit pupil center along chief ray).
        let opl_chief_sphere = chief.final_ray.opl - chief.image_index * r_ref;

        let n = n_grid.max(3);
        let mut raw_samples = Vec::new();
        for iy in 0..n {
            let py = -1.0 + 2.0 * (iy as f64 + 0.5) / (n as f64);
            for ix in 0..n {
                let px = -1.0 + 2.0 * (ix as f64 + 0.5) / (n as f64);
                if px * px + py * py > 1.0 {
                    continue;
                }
                let rec = self.trace_ray(launch_ray(px, py), wavelength_m, temp_k);
                if !rec.final_ray.valid {
                    continue;
                }
                let q = rec.final_ray.pos;
                let d = rec.final_ray.dir;
                // Intersect backward ray q - s*d with sphere |q - s*d - chief_hit|^2 = r_ref^2.
                let dq = [
                    q[0] - chief_hit[0],
                    q[1] - chief_hit[1],
                    q[2] - chief_hit[2],
                ];
                // |dq - s d|^2 = r_ref^2  =>  s^2 - 2*(dq.d)*s + (|dq|^2 - r_ref^2) = 0
                let b_half = dot3(dq, d);
                let c_term = dot3(dq, dq) - r_ref * r_ref;
                let disc = (b_half * b_half - c_term).max(0.0);
                // Want point on incoming side (s > 0 in refractive/focusing system, closest to chief_exit_dir)
                let s1 = b_half + disc.sqrt();
                let s2 = b_half - disc.sqrt();
                let p_sphere_1 = [q[0] - s1 * d[0], q[1] - s1 * d[1], q[2] - s1 * d[2]];
                let p_sphere_2 = [q[0] - s2 * d[0], q[1] - s2 * d[1], q[2] - s2 * d[2]];
                let align_1 = dot3(
                    [
                        p_sphere_1[0] - chief_hit[0],
                        p_sphere_1[1] - chief_hit[1],
                        p_sphere_1[2] - chief_hit[2],
                    ],
                    chief_exit_dir,
                );
                let align_2 = dot3(
                    [
                        p_sphere_2[0] - chief_hit[0],
                        p_sphere_2[1] - chief_hit[1],
                        p_sphere_2[2] - chief_hit[2],
                    ],
                    chief_exit_dir,
                );
                // Exit sphere lies upstream of image plane (alignment with chief_exit_dir is negative).
                let s = if align_1 < align_2 { s1 } else { s2 };
                let opl_at_sphere = rec.final_ray.opl - rec.image_index * s;
                let opd_m = opl_at_sphere - opl_chief_sphere;
                raw_samples.push(PupilSample {
                    px,
                    py,
                    image_hit: q,
                    opd_m,
                    opd_waves: opd_m / wavelength_m,
                });
            }
        }

        if raw_samples.is_empty() {
            return Err("All pupil rays were vignetted".into());
        }

        let m = raw_samples.len() as f64;
        let cx = raw_samples.iter().map(|s| s.image_hit[0]).sum::<f64>() / m;
        let cy = raw_samples.iter().map(|s| s.image_hit[1]).sum::<f64>() / m;
        let rms_spot_radius_m = (raw_samples
            .iter()
            .map(|s| (s.image_hit[0] - cx).powi(2) + (s.image_hit[1] - cy).powi(2))
            .sum::<f64>()
            / m)
            .sqrt();

        let mean_opd_m = raw_samples.iter().map(|s| s.opd_m).sum::<f64>() / m;
        let rms_wfe_m = (raw_samples
            .iter()
            .map(|s| (s.opd_m - mean_opd_m).powi(2))
            .sum::<f64>()
            / m)
            .sqrt();
        let min_w = raw_samples
            .iter()
            .map(|s| s.opd_waves)
            .fold(f64::INFINITY, f64::min);
        let max_w = raw_samples
            .iter()
            .map(|s| s.opd_waves)
            .fold(f64::NEG_INFINITY, f64::max);

        let paraxial_efl_m = self.paraxial_efl_bfl(wavelength_m, temp_k).map(|(e, _)| e);
        let f_number = paraxial_efl_m.map(|e| (e / (2.0 * stop_radius)).abs());

        Ok(PupilTraceResult {
            samples: raw_samples,
            chief_hit,
            centroid_xy: [cx, cy],
            rms_spot_radius_m,
            rms_wfe_m,
            rms_wfe_waves: rms_wfe_m / wavelength_m,
            pv_waves: max_w - min_w,
            paraxial_efl_m,
            f_number,
        })
    }
}

fn intersect_surface(ray: &Ray, s: &OpticalSurface) -> Option<(f64, [f64; 3], [f64; 3])> {
    if ray.dir[2].abs() < 1e-12 {
        return None;
    }
    let mut t = (s.z_vertex - ray.pos[2]) / ray.dir[2];

    if matches!(s.shape, SurfaceShape::Plane) {
        if t < 0.0 {
            return None;
        }
        let hit = [
            ray.pos[0] + t * ray.dir[0],
            ray.pos[1] + t * ray.dir[1],
            ray.pos[2] + t * ray.dir[2],
        ];
        return Some((t, hit, [0.0, 0.0, 1.0]));
    }

    // Damped Newton-Raphson for f(t) = pos_z + t*dir_z - s.z_vertex - z_sag(x(t), y(t)) = 0
    for _ in 0..40 {
        let x = ray.pos[0] + t * ray.dir[0];
        let y = ray.pos[1] + t * ray.dir[1];
        let z = ray.pos[2] + t * ray.dir[2];
        let (zsag, gx, gy) = s.shape.sag_and_grad(x, y)?;
        let f = z - s.z_vertex - zsag;
        if f.abs() < 1e-13 {
            let n = normalize3([-gx, -gy, 1.0]);
            return if t > -1e-12 {
                Some((t.max(0.0), [x, y, z], n))
            } else {
                None
            };
        }
        let df = ray.dir[2] - gx * ray.dir[0] - gy * ray.dir[1];
        if df.abs() < 1e-14 {
            return None;
        }
        let dt = (f / df).clamp(-s.semi_diameter, s.semi_diameter);
        t -= dt;
    }

    let x = ray.pos[0] + t * ray.dir[0];
    let y = ray.pos[1] + t * ray.dir[1];
    let z = ray.pos[2] + t * ray.dir[2];
    let (zsag, gx, gy) = s.shape.sag_and_grad(x, y)?;
    if (z - s.z_vertex - zsag).abs() < 1e-9 && t > -1e-12 {
        Some((t.max(0.0), [x, y, z], normalize3([-gx, -gy, 1.0])))
    } else {
        None
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = dot3(a, a).sqrt().max(1e-30);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Computes thin-lens paraxial focal length `1 / f = (n - 1) * (1 / R1 - 1 / R2)`.
pub fn thin_lens_focal_length(n: f64, r1: f64, r2: f64) -> f64 {
    let c1 = if r1.is_finite() && r1 != 0.0 {
        1.0 / r1
    } else {
        0.0
    };
    let c2 = if r2.is_finite() && r2 != 0.0 {
        1.0 / r2
    } else {
        0.0
    };
    let power = (n - 1.0) * (c1 - c2);
    if power.abs() < 1e-18 {
        f64::INFINITY
    } else {
        1.0 / power
    }
}

/// Computes `2 * PI` helper export.
pub const TWO_PI: f64 = 2.0 * PI;
