//! Connector assembly: rigid attachments, mechanical joints, springs/dampers, gears/drivelines,
//! motors, couplings, probes, and vehicle/analysis connectors.

use super::bcs::boundary_condition;
use super::{
    AnalysisReq, Anchor, ArrowMeta, ArrowSrc, Ctx, Extent, GearOrbitDrive, GearPreviewDrive, LinkStyle, NodeSet, P,
    Probe, Ref, Target, Visual, dot3, parse_points, qrot,
};
use crate::chrono::{FrameRef, Sim};
use crate::library;
use crate::math::{v3_add as add, v3_cross as cross, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use crate::model::{FnSpec, Project};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub(crate) mod params {
    use crate::comp_def::{AXIS_MODES, BUSHING_TYPES, LOC_MODES, TIME_STUDIES};
    use crate::model::FnSpec;

    const PTS_HELP: &str = "Points the curve passes through, absolute coordinates 'x y z; x y z; …' (a cubic B-spline). The curve is attached to part B.";
    const TOOTH_HELP: &str = "Number of teeth; together with normal module m_n and helix angle β fixes reference pitch radius r = z·m_n/(2·cos β) and exact transmission ratio.";
    const SHAFT_AXIS_HELP: &str = "direction of both parallel shafts, in the frame of body A at the start; body B takes the same direction in space";
    const MODULE_HELP: &str = "Normal module m_n [mm] (pitch diameter d = z·m_n / cos β).";
    const HELIX_HELP: &str = "Helix / spiral angle β [deg] (0 = spur / straight; non-zero = helical / herringbone / spiral).";
    const FACE_WIDTH_HELP: &str = "Common working face width b [mm].";
    const MICROGEOM_HELP: &str = "Enable flank microgeometry modifications (tip/root relief, profile/lead crowning, end relief, helix slope, misalignment, and tooth chamfers).";
    const TVM_POST_HELP: &str = "Include time-varying mesh stiffness modulation in NVH post-analysis.";
    const GEAR_SIZING_RADII: &[&str] = &["Module & teeth", "Pitch radii"];
    const GEAR_SIZING_RATIO: &[&str] = &["Module & teeth", "Ratio"];
    const GEAR_SIZING_PLANETARY: &[&str] = &["Module & teeth", "Ordinary ratio t0"];
    const GEAR_SIZING_RACK: &[&str] = &["Module & teeth", "Pitch radius"];
    const GEAR_TOOTH_FORMS_3D: &[&str] = &["Spur", "Helical", "Herringbone", "Bevel"];
    const GEAR_TOOTH_FORMS_CYL: &[&str] = &["Spur", "Helical", "Herringbone"];
    const GEAR_ANGLED_FORMS_3D: &[&str] = &["Helical", "Herringbone", "Bevel"];
    const GEAR_ANGLED_FORMS_CYL: &[&str] = &["Helical", "Herringbone"];
    const GEAR_MESH_MODES: &[&str] = &[
        "Kinematic (rigid)",
        "Compliant (elastic teeth)",
        "Time-varying mesh (TVMS + microgeometry)",
    ];
    const GEAR_COMPLIANT_MODES: &[&str] = &[
        "Compliant (elastic teeth)",
        "Time-varying mesh (TVMS + microgeometry)",
    ];
    const GEAR_STIFF_MODES: &[&str] = &["From geometry & material", "Manual"];
    const GEAR_PREVIEW_MODES: &[&str] = &["Auto (when no 3D parts)", "Always", "Off"];
    const GEAR_PREVIEW_HELP: &str = "3D solid gear preview for 0D drivetrain gears: Auto shows the preview only when the model has no explicit 3D parts/housings (preventing 0D gears from protruding out of 3D assemblies); Always forces the preview on; Off hides it.";

    crate::define_params! {
        #[allow(dead_code)]
        pub struct LocationParams {
            loc_mode: choice("Location", "Placement", LOC_MODES, "Auto (between parts)")
                .help("Auto: at the finite element node if a beam or shell node is connected. Otherwise at the center of the overlap of the two parts' bounding boxes (or the midpoint of their closest points), or at the body origin when the other side is ground."),
            pos: vec3("Absolute position", "Placement", "m", [0.0; 3])
                .when("loc_mode", &["Absolute"])
                .help("Joint or connector frame origin in absolute world coordinates [m] (used when Location is set to Absolute)."),
            offset: vec3("Offset in the part frame", "Placement", "m", [0.0; 3])
                .when("loc_mode", &["Relative to A", "Relative to B"]),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct LocationAxisParams {
            axis_mode: choice("Axis given", "Placement", AXIS_MODES, "Absolute"),
            axis: vec3("Axis direction", "Placement", "-", [0.0, 0.0, 1.0]),
        }
    }

    crate::define_params! {
        pub struct TwoPointParams {
            pt_mode: choice("Points given", "Placement", &["Absolute", "Relative to parts", "Part origins"], "Absolute"),
            pa: vec3("Point on A", "Placement", "m", [0.0; 3])
                .when("pt_mode", &["Absolute", "Relative to parts"]),
            pb: vec3("Point on B", "Placement", "m", [1.0, 0.0, 0.0])
                .when("pt_mode", &["Absolute", "Relative to parts"]),
        }
    }

    crate::define_params! {
        pub struct SlopeClampParams {
            dir_mode: choice("Direction", "Main", &["Current slope", "Direction (absolute)"], "Current slope"),
            dir: vec3("Direction (absolute)", "Main", "-", [1.0, 0.0, 0.0])
                .when("dir_mode", &["Direction (absolute)"]),
        }
    }

    crate::define_params! {
        pub struct NodeFaceTieParams {
            max_gap: num("Max. gap", "Main", "m", 0.01)
                .help("nodes farther than this from the other surface are not tied"),
        }
    }

    crate::define_params! {
        pub struct FeCyclicTieParams {
            angle_deg: num("Sector angle", "Main", "deg", 45.0)
                .help("Rotation angle θ [deg] mapping the master face onto the slave face about 'axis' through 'origin' (enforces u_slave = R(axis, θ) · u_master)."),
            axis: vec3("Rotation axis", "Main", "-", [0.0, 0.0, 1.0])
                .help("Cyclic symmetry axis direction (normalized automatically)."),
            origin: vec3("Axis origin", "Main", "m", [0.0; 3])
                .help("Point [x0, y0, z0] [m] lying on the cyclic symmetry axis."),
            tol: num("Matching tolerance", "Main", "m", 1e-3)
                .help("Maximum distance [m] between rotated master node R·(x_m − x_0) + x_0 and its paired slave node."),
        }
    }

    crate::define_params! {
        pub struct BeamSleeveParams {
            pos: vec3("Outlet position (absolute)", "Main", "m", [0.0; 3])
                .help("Initial position of the sliding beam outlet in absolute world coordinates [m], attached to the guide body frame."),
        }
    }

    crate::define_params! {
        pub struct JointBrakeParams {
            tmax: num("Max. braking torque", "Main", "N·m", 100.0),
            modulation: func("Brake command", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }),
            stick: num("Sticking coefficient", "Main", "-", 1.0)
                .help("ratio of static to dynamic braking torque"),
            fade_tc: num("Thermal fade coefficient", "Thermal", "1/K", 0.0)
                .help("Linear thermal fade slope α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables fade."),
            fade_t_ref: num("Fade reference temperature", "Thermal", "K", 293.15)
                .help("Reference temperature T_ref [K] at which nominal braking torque applies."),
            fade_min: num("Minimum fade torque factor", "Thermal", "-", 0.2)
                .help("Lower clamp on the thermal fade factor μ(T)/μ₀ (0 to 1)."),
        }
    }

    crate::define_params! {
        pub struct ClearanceJointParams {
            clearance: num("Radial clearance", "Main", "m", 0.001),
            diameter: num("Pin diameter", "Main", "m", 0.02),
            friction: num("Friction coefficient", "Main", "-", 0.1),
            restitution: num("Restitution", "Main", "-", 0.5),
        }
    }

    crate::define_params! {
        pub struct LinActuatorParams {
            offset: num("Distance offset (<0: initial)", "Main", "m", -1.0),
            fn_spec("fn"): func("Distance change f(t)", "Main", "t [s]", "m", FnSpec::Sine { amp: 0.05, freq: 1.0, phase: 0.0, offset: 0.0 }),
        }
    }

    crate::define_params! {
        pub struct PointSplineParams {
            pa: vec3("Follower point (absolute)", "Main", "m", [0.0; 3]),
            points: text("Curve points", "Main", "0 0 0; 0.5 0.2 0; 1 0 0")
                .help(PTS_HELP),
        }
    }

    crate::define_params! {
        pub struct TrajectoryParams {
            pa: vec3("Follower point (absolute)", "Main", "m", [0.0; 3]),
            points: text("Curve points", "Main", "0 0 0; 0.5 0.2 0; 1 0 0")
                .help(PTS_HELP),
            fn_spec("fn"): func("Time law s(t)", "Main", "t [s]", "-", FnSpec::Ramp { y0: 0.0, slope: 0.25 }),
        }
    }

    crate::define_params! {
        pub struct FeederParams {
            pos: vec3("Vibration reference point", "Main", "m", [0.0; 3])
                .help("Reference point [m] in absolute world coordinates about which the virtual rotational vibration velocity acts."),
            v: vec3("Translational vibration velocity", "Main", "m/s", [0.1, 0.0, 0.05])
                .help("velocity amplitudes of the virtual vibration. Feeders vibrate along an inclined line, so transport needs a component normal to the surface"),
            w: vec3("Rotational vibration velocity", "Main", "rad/s", [0.0; 3])
                .help("Virtual rotational vibration velocity amplitudes [rad/s] about the reference point (combines with translational velocity to transport parts along curved or bowl feeders)."),
        }
    }

    crate::define_params! {
        pub struct AddedInertiaParams {
            mass: num("Added mass", "Main", "kg", 1.0),
            offset: vec3("Center of the added mass (body frame)", "Main", "m", [0.0; 3]),
            ixx: vec3("Added moments of inertia", "Main", "kg·m²", [0.0; 3]),
            ixy: vec3("Added products of inertia", "Main", "kg·m²", [0.0; 3]),
        }
    }

    crate::define_params! {
        pub struct HydroAddedMassParams {
            m: vec3("Added mass (x, y, z)", "Main", "kg", [10.0, 10.0, 10.0]),
            j: vec3("Added inertia (rx, ry, rz)", "Main", "kg·m²", [0.0; 3]),
            frame: choice("Coefficient axes", "Main", &["Inertial (absolute)", "Body"], "Inertial (absolute)"),
        }
    }

    crate::define_params! {
        pub struct JointLimitsParams {
            limits: boolean("Limits", "Limits", false)
                .help("end stops on the joint coordinate, measured from the initial configuration (0 = as assembled)"),
            lim_min: num("Lower limit", "Limits", "-", -1.0)
                .when("limits", &["true"]),
            lim_max: num("Upper limit", "Limits", "-", 1.0)
                .when("limits", &["true"]),
        }
    }

    crate::define_params! {
        pub struct DistanceZParams {
            distance: num("Distance", "Main", "m", 0.0),
        }
    }

    crate::define_params! {
        pub struct UniversalJointParams {
            axis_b: vec3("Shaft direction of B (absolute)", "Placement", "-", [0.0; 3])
                .help("direction of B's shaft for an angled Cardan joint; 0 0 0: both cross arms perpendicular to the axis"),
        }
    }

    crate::define_params! {
        pub struct GenericJointParams {
            cx: boolean("Constrain X", "DOFs", true),
            cy: boolean("Constrain Y", "DOFs", true),
            cz: boolean("Constrain Z", "DOFs", true),
            crx: boolean("Constrain rotation X", "DOFs", false),
            cry: boolean("Constrain rotation Y", "DOFs", false),
            crz: boolean("Constrain rotation Z", "DOFs", false),
        }
    }

    crate::define_params! {
        pub struct RevSphParams {
            axis: vec3("Revolute axis (absolute)", "Placement", "-", [0.0, 0.0, 1.0]),
        }
    }

    crate::define_params! {
        pub struct RevTransParams {
            axis: vec3("Revolute axis (absolute)", "Placement", "-", [0.0, 0.0, 1.0]),
            dir_x: vec3("Translation direction (absolute)", "Placement", "-", [1.0, 0.0, 0.0]),
        }
    }

    crate::define_params! {
        pub struct TsdaParams {
            law: choice("Force law", "Main", &["Linear", "Nonlinear table"], "Linear"),
            k: num("Stiffness", "Main", "N/m", 1000.0)
                .when("law", &["Linear"]),
            c: num("Damping", "Main", "N·s/m", 10.0),
            f_defl: func("Spring force F(deflection)", "Main", "deflection [m]", "N", FnSpec::Table { pts: vec![[-0.1, -200.0], [0.0, 0.0], [0.1, 100.0]] })
                .when("law", &["Nonlinear table"]),
            l0: num("Rest length (<0: initial)", "Main", "m", -1.0),
            force: func("Actuator force", "Main", "t [s]", "N", FnSpec::Const { v: 0.0 })
                .help("positive pushes A and B apart. The 'force' output channel uses the same sign: a stretched spring reports a negative force"),
            c_temp_tc: num("Damping temperature coefficient", "Thermal", "1/K", 0.0)
                .help("Exponential damping temperature coefficient α_c [1/K] in c(T) = c₀·exp(α_c·(T − T_ref)); 0 = constant damping."),
            c_t_ref: num("Damping reference temperature", "Thermal", "K", 293.15)
                .help("Reference temperature T_ref [K] at which nominal damping c₀ applies."),
        }
    }

    crate::define_params! {
        pub struct FeRbe2Params {
            cm: text("Constrained components (CM)", "Main", "123456")
                .help("Nastran CM digits in the axes of the reference body: 1-3 translations x, y, z, 4-6 rotations about x, y, z (nodes with rotations only: beams and shells)"),
        }
    }

    crate::define_params! {
        pub struct BoltPretensionParams {
            force: num("Pretension force", "Main", "N", 1e4),
            fn_spec("fn"): func("Preload history (factor)", "Main", "t [s]", "-", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.1, y1: 1.0 }),
            t_lock: num("Lock time", "Main", "s", 0.15)
                .help("Simulation time [s] at which the pretension force motor switches off and the section locks at its reached axial closure so external loads share with the clamped flange."),
            axis: vec3("Bolt axis (from side a to side b)", "Main", "-", [0.0, 0.0, 1.0]),
            ref_mass: num("Reference mass", "Advanced", "kg", 1e-3)
                .help("Small auxiliary mass [kg] assigned to the two internal RBE3 reference bodies at the cut faces (should be negligible compared to the bolt mass, yet large enough for numerical conditioning)."),
        }
    }

    crate::define_params! {
        pub struct RsdaParams {
            k: num("Stiffness", "Main", "N·m/rad", 100.0),
            c: num("Damping", "Main", "N·m·s/rad", 1.0),
            angle0: num("Rest angle", "Main", "rad", 0.0)
                .help("relative to the initial configuration; the 'angle' output is the deflection from this rest angle"),
            torque: func("Actuator torque", "Main", "t [s]", "N·m", FnSpec::Const { v: 0.0 }),
            c_temp_tc: num("Damping temperature coefficient", "Thermal", "1/K", 0.0)
                .help("Exponential damping temperature coefficient α_c [1/K] in c(T) = c₀·exp(α_c·(T − T_ref)); 0 = constant damping."),
            c_t_ref: num("Damping reference temperature", "Thermal", "K", 293.15)
                .help("Reference temperature T_ref [K] at which nominal damping c₀ applies."),
        }
    }

    crate::define_params! {
        pub struct BushingParams {
            bushing_type("type"): choice("Type", "Main", BUSHING_TYPES, "Generic (6 DOF)"),
            kt: vec3("Translational stiffness", "Main", "N/m", [1e5, 1e5, 1e5]),
            ct: vec3("Translational damping", "Main", "N·s/m", [1e2, 1e2, 1e2]),
            kr: vec3("Rotational stiffness", "Main", "N·m/rad", [1e3, 1e3, 1e3])
                .when("type", &["Generic (6 DOF)", "Mate (6 DOF, ChLinkMate-style)"]),
            cr: vec3("Rotational damping", "Main", "N·m·s/rad", [1.0, 1.0, 1.0])
                .when("type", &["Generic (6 DOF)", "Mate (6 DOF, ChLinkMate-style)"]),
            yield_force("yield"): vec3("Plastic yield force", "Main", "N", [1e3, 1e3, 1e3])
                .when("type", &["Plastic (translations)"])
                .help("Force beyond which the translational bushing deforms plastically."),
        }
    }

    crate::define_params! {
        pub struct ScrewParams {
            pitch: num("Thread pitch (per turn)", "Main", "m", 0.01),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct Gear3dParams {
            sizing: choice("Sizing", "Main", GEAR_SIZING_RADII, "Module & teeth"),
            tooth_form: choice("Tooth form", "Main", GEAR_TOOTH_FORMS_3D, "Spur"),
            epicyclic: boolean("Internal (ring) gear", "Main", false)
                .when("tooth_form", GEAR_TOOTH_FORMS_CYL),
            module_mm: num("Normal module m_n", "Main", "mm", 5.0)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            teeth_a: int("Teeth A (pinion)", "Main", 20)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            teeth_b: int("Teeth B (wheel)", "Main", 40)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            ra: num("Pitch radius A", "Main", "m", 0.1)
                .when("sizing", &["Pitch radii"]),
            rb: num("Pitch radius B", "Main", "m", 0.2)
                .when("sizing", &["Pitch radii"]),
            alpha: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            beta: num("Helix / spiral angle β", "Main", "deg", 0.0)
                .when("tooth_form", GEAR_ANGLED_FORMS_3D)
                .help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 25.0).help(FACE_WIDTH_HELP),
            profile_shift_a: num("Profile shift A (x1)", "Main", "-", 0.0),
            profile_shift_b: num("Profile shift B (x2)", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            axis: vec3("Shaft axis (body A frame)", "Main", "-", [0.0, 0.0, 1.0]).help(SHAFT_AXIS_HELP),
            axis_b: vec3("Shaft axis B (body B frame)", "Main", "-", [1.0, 0.0, 0.0])
                .when("tooth_form", &["Bevel"])
                .help("Direction of shaft B in body B's local frame for intersecting bevel gears."),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Pinion tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Wheel tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Pinion root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Wheel root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            mesh_mode: choice("Mesh compliance", "Mesh Contact", GEAR_MESH_MODES, "Kinematic (rigid)"),
            stiffness_mode: choice("Stiffness source", "Mesh Contact", GEAR_STIFF_MODES, "From geometry & material")
                .when("mesh_mode", GEAR_COMPLIANT_MODES),
            k: num("Normal mesh stiffness k", "Mesh Contact", "N/m", 1e8)
                .when("mesh_mode", GEAR_COMPLIANT_MODES)
                .when("stiffness_mode", &["Manual"]),
            c: num("Normal mesh damping c", "Mesh Contact", "N·s/m", 1e3)
                .when("mesh_mode", GEAR_COMPLIANT_MODES),
            young_gpa: num("Gear Young's modulus E", "Mesh Contact", "GPa", 206.0)
                .when("mesh_mode", GEAR_COMPLIANT_MODES)
                .when("stiffness_mode", &["From geometry & material"]),
            poisson: num("Gear Poisson ratio ν", "Mesh Contact", "-", 0.30)
                .when("mesh_mode", GEAR_COMPLIANT_MODES)
                .when("stiffness_mode", &["From geometry & material"]),
            ref_torque_nm: num("Reference pinion torque", "Mesh Contact", "N·m", 100.0)
                .when("mesh_mode", &["Time-varying mesh (TVMS + microgeometry)"]),
            show_3d_gears: boolean("Show 3D solid gears", "Visualization", true),
            bore_ratio: num("Bore radius ratio", "Visualization", "-", 0.25)
                .when("show_3d_gears", &["true"]),
            shafts: choice("Shafts through", "Placement", &["Body origins", "Absolute points"], "Body origins"),
            pos_a: vec3("Point on shaft A (absolute)", "Placement", "m", [0.0; 3])
                .when("shafts", &["Absolute points"]),
            pos_b: vec3("Point on shaft B (absolute)", "Placement", "m", [0.0; 3])
                .when("shafts", &["Absolute points"]),
        }
    }

    crate::define_params! {
        pub struct PulleyParams {
            ra: num("Pulley radius A", "Main", "m", 0.1),
            rb: num("Pulley radius B", "Main", "m", 0.2),
            teeth_a: int("Teeth A (toothed belt)", "Main", 0).help(TOOTH_HELP),
            teeth_b: int("Teeth B (toothed belt)", "Main", 0).help(TOOTH_HELP),
            axis: vec3("Shaft axis (body A frame)", "Main", "-", [0.0, 0.0, 1.0]).help(SHAFT_AXIS_HELP),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct RackPinionParams {
            sizing: choice("Sizing", "Main", GEAR_SIZING_RACK, "Module & teeth"),
            module_mm: num("Normal module m_n", "Main", "mm", 5.0)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            teeth_a: int("Pinion teeth", "Main", 20)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            radius: num("Pinion pitch radius", "Main", "m", 0.05)
                .when("sizing", &["Pitch radius"]),
            alpha: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Main", "deg", 0.0).help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 25.0).help(FACE_WIDTH_HELP),
            rack_length: num("Rack length", "Main", "m", 0.4),
            profile_shift_a: num("Pinion profile shift x1", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            show_3d_gears: boolean("Show 3D solid gears", "Visualization", true),
            pinion_pos: vec3("Pinion center (absolute)", "Placement", "m", [0.0; 3])
                .help("Center of the pinion pitch circle in absolute world coordinates [m]."),
            pinion_axis: vec3("Pinion axis (absolute)", "Placement", "-", [0.0, 0.0, 1.0])
                .help("Pinion rotation axis direction [-] in absolute world coordinates (normalized automatically)."),
            rack_dir: vec3("Rack direction (absolute)", "Placement", "-", [1.0, 0.0, 0.0])
                .help("Rack translation direction [-] in absolute world coordinates (normalized automatically; perpendicular to the pinion axis)."),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Pinion tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Rack tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Pinion root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Rack root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
        }
    }

    crate::define_params! {
        pub struct MotorDriveParams {
            mode: choice("Control", "Main", &["Angle", "Position", "Speed", "Torque", "Force"], "Speed"),
            fn_spec("fn"): func("Set-point", "Main", "t [s]", "-", FnSpec::Const { v: std::f64::consts::PI }),
            guide: choice("Guide constraint", "Main", &["Revolute", "Cylindrical", "Prismatic", "Free"], "Revolute"),
        }
    }

    crate::define_params! {
        pub struct HydraulicActuatorParams {
            input: func("Valve command", "Main", "t [s]", "-", FnSpec::Sine { amp: 1.0, freq: 0.5, phase: 0.0, offset: 0.0 })
                .help("−1 to 1"),
            p_pump: num("Pump pressure", "Circuit", "Pa", 7.6e6),
            p_tank: num("Tank pressure", "Circuit", "Pa", 0.541e6),
            l1: num("Initial chamber length 1", "Cylinder", "m", 0.221),
            l2: num("Initial chamber length 2", "Cylinder", "m", 0.221),
            p1: num("Initial chamber pressure 1", "Cylinder", "Pa", 4.163e6),
            p2: num("Initial chamber pressure 2", "Cylinder", "Pa", 3.461e6),
            f0: num("Initial load (0 = none)", "Cylinder", "N", 0.0)
                .help("Force the cylinder carries at the start (positive pushes A and B apart): the piston-side initial pressure is then set to (f0 + p2·A2)/A1, replacing 'Initial chamber pressure 1'"),
            piston_d: num("Piston diameter", "Cylinder", "m", 0.08)
                .help("bore; piston-side area A1 = π·D²/4"),
            rod_d: num("Rod diameter", "Cylinder", "m", 0.035)
                .help("rod-side area A2 = π·(D² − d²)/4. The force is p1·A1 − p2·A2 minus Chrono's fixed viscous friction of 1e5 N·s/m and end-stop dampers"),
        }
    }

    crate::define_params! {
        pub struct ShaftBodyParams {
            axis: vec3("Axis (body frame)", "Main", "-", [0.0, 0.0, 1.0]),
        }
    }

    crate::define_params! {
        pub struct ShaftBodyTransParams {
            axis: vec3("Direction (body frame)", "Main", "-", [1.0, 0.0, 0.0]),
            pos: vec3("Point (body frame)", "Main", "m", [0.0; 3])
                .help("Attachment point [m] in the body's local reference frame where the translational shaft force acts."),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct GearboxParams {
            gearbox_type("type"): choice("Type", "Main", &["Parallel shafts", "Angled (bevel)"], "Parallel shafts"),
            sizing: choice("Sizing", "Main", GEAR_SIZING_RATIO, "Module & teeth"),
            tooth_form: choice("Tooth form", "Main", GEAR_TOOTH_FORMS_CYL, "Spur"),
            internal: boolean("Internal (ring) gear", "Main", false)
                .when("sizing", &["Module & teeth"]),
            teeth_in: int("Teeth input", "Main", 20)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            teeth_out: int("Teeth output", "Main", 40)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            module_mm: num("Normal module m_n", "Main", "mm", 3.0)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            ratio: num("Transmission ratio", "Main", "-", 0.5)
                .when("sizing", &["Ratio"])
                .help("speed ratio ω_out / ω_in; negative when the output turns against the input (external gear pair)"),
            pressure_angle_deg: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Main", "deg", 0.0)
                .when("tooth_form", GEAR_ANGLED_FORMS_CYL)
                .help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 25.0).help(FACE_WIDTH_HELP),
            profile_shift_a: num("Profile shift input (x1)", "Main", "-", 0.0),
            profile_shift_b: num("Profile shift output (x2)", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            dir: vec3("Shaft direction (housing frame)", "Main", "-", [0.0, 0.0, 1.0])
                .when("type", &["Parallel shafts"]),
            dir1: vec3("Input direction (housing frame)", "Main", "-", [1.0, 0.0, 0.0])
                .when("type", &["Angled (bevel)"])
                .help("Direction vector [-] of the input shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
            dir2: vec3("Output direction (housing frame)", "Main", "-", [0.0, 1.0, 0.0])
                .when("type", &["Angled (bevel)"])
                .help("Direction vector [-] of the output shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
            eta: num("Mesh efficiency η", "Losses", "-", 1.0)
                .help("Meshing efficiency η in (0, 1]; 1.0 = ideal lossless gearbox. When η < 1, mesh loss P_loss = (1 − η)·|T_in·ω_in| adds input drag torque and feeds heat into the optional 'heat' interface."),
            show_3d_preview: choice("3D gear preview", "Visualization", GEAR_PREVIEW_MODES, "Auto (when no 3D parts)")
                .help(GEAR_PREVIEW_HELP),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Pinion tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Wheel tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Pinion root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Wheel root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
        }
    }

    crate::define_params! {
        pub struct TorsionSpringParams {
            k: num("Torsional stiffness", "Main", "N·m/rad", 1000.0),
            c: num("Torsional damping", "Main", "N·m·s/rad", 1.0),
            phase: num("Rest phase", "Main", "rad", 0.0),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct ElasticGearParams {
            sizing: choice("Sizing", "Main", GEAR_SIZING_RADII, "Module & teeth"),
            tooth_form: choice("Tooth form", "Main", GEAR_TOOTH_FORMS_CYL, "Spur"),
            internal: boolean("Internal (ring) gear", "Main", false),
            module_mm: num("Normal module m_n", "Main", "mm", 5.0)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            teeth_a: int("Teeth A (pinion)", "Main", 20)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            teeth_b: int("Teeth B (wheel)", "Main", 40)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            ra: num("Pitch radius A", "Main", "m", 0.05)
                .when("sizing", &["Pitch radii"]),
            rb: num("Pitch radius B", "Main", "m", 0.1)
                .when("sizing", &["Pitch radii"]),
            pressure_angle_deg: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Main", "deg", 0.0)
                .when("tooth_form", GEAR_ANGLED_FORMS_CYL)
                .help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 25.0).help(FACE_WIDTH_HELP),
            profile_shift_a: num("Profile shift A (x1)", "Main", "-", 0.0),
            profile_shift_b: num("Profile shift B (x2)", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            stiffness_mode: choice("Stiffness source", "Compliance", GEAR_STIFF_MODES, "Manual"),
            k: num("Teeth stiffness k", "Compliance", "N/m", 1e8)
                .when("stiffness_mode", &["Manual"]),
            c: num("Teeth damping c", "Compliance", "N·s/m", 1e3),
            young_gpa: num("Gear Young's modulus E", "Compliance", "GPa", 206.0)
                .when("stiffness_mode", &["From geometry & material"]),
            poisson: num("Gear Poisson ratio ν", "Compliance", "-", 0.30)
                .when("stiffness_mode", &["From geometry & material"]),
            ref_torque_nm: num("Reference pinion torque", "Compliance", "N·m", 100.0),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Compliance", false)
                .help("Modulate elastic_gear mesh stiffness k_m(θ) and static transmission error e(θ) at tooth-pass harmonics."),
            show_3d_preview: choice("3D gear preview", "Visualization", GEAR_PREVIEW_MODES, "Auto (when no 3D parts)")
                .help(GEAR_PREVIEW_HELP),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Pinion tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Wheel tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Pinion root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Wheel root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
        }
    }

    crate::define_params! {
        pub struct FreewheelParams {
            mode: choice("Mode", "Main", &["Jamming", "Ratcheting"], "Jamming"),
            teeth: int("Ratchet teeth", "Main", 24)
                .when("mode", &["Ratcheting"]),
            reverse: boolean("Free in reverse direction", "Main", false)
                .help("off: A may overrun B forward and drives B backward; on: A may turn backward relative to B and drives B forward (bicycle freewheel, A = sprocket)"),
        }
    }

    crate::define_params! {
        pub struct AppliedTorqueParams {
            torque: func("Torque", "Main", "t [s]", "N·m", FnSpec::Const { v: 10.0 })
                .when("@study", TIME_STUDIES),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct GearParams {
            sizing: choice("Sizing", "Main", GEAR_SIZING_RATIO, "Module & teeth"),
            tooth_form: choice("Tooth form", "Main", GEAR_TOOTH_FORMS_CYL, "Spur"),
            internal: boolean("Internal (ring) gear", "Main", false)
                .when("sizing", &["Module & teeth"]),
            teeth_in: int("Teeth input", "Main", 20)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            teeth_out: int("Teeth output", "Main", 40)
                .when("sizing", &["Module & teeth"])
                .help(TOOTH_HELP),
            module_mm: num("Normal module m_n", "Main", "mm", 3.0)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            ratio: num("Transmission ratio", "Main", "-", -0.5)
                .when("sizing", &["Ratio"])
                .help("speed ratio ω_out / ω_in (the inverse of a reduction ratio i = ω_in / ω_out); negative for an external gear pair, so a 3.5:1 reduction of an external pair is −1/3.5"),
            pressure_angle_deg: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Main", "deg", 0.0)
                .when("tooth_form", GEAR_ANGLED_FORMS_CYL)
                .help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 25.0).help(FACE_WIDTH_HELP),
            profile_shift_a: num("Profile shift input (x1)", "Main", "-", 0.0),
            profile_shift_b: num("Profile shift output (x2)", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            eta: num("Mesh efficiency η", "Losses", "-", 1.0)
                .help("Meshing efficiency η in (0, 1]; 1.0 = ideal lossless gear. When η < 1, mesh loss P_loss = (1 − η)·|T_in·ω_in| adds input drag torque and feeds heat into the optional 'heat' interface."),
            show_3d_preview: choice("3D gear preview", "Visualization", GEAR_PREVIEW_MODES, "Auto (when no 3D parts)")
                .help(GEAR_PREVIEW_HELP),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Pinion tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Wheel tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Pinion root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Wheel root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
        }
    }

    crate::define_params! {
        pub struct ClutchBrakeParams {
            tmax: num("Max. transmitted torque", "Main", "N·m", 200.0),
            modulation: func("Engagement", "Main", "t [s]", "-", FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.0, y1: 1.0 })
                .help("0 = open, 1 = fully engaged"),
            fade_tc: num("Thermal fade coefficient", "Thermal", "1/K", 0.0)
                .help("Linear thermal fade slope α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables fade."),
            fade_t_ref: num("Fade reference temperature", "Thermal", "K", 293.15)
                .help("Reference temperature T_ref [K] at which nominal clutch torque applies."),
            fade_min: num("Minimum fade torque factor", "Thermal", "-", 0.2)
                .help("Lower clamp on the thermal fade factor μ(T)/μ₀ (0 to 1)."),
        }
    }

    crate::define_params! {
        pub struct MotorSpeedParams {
            speed: func("Speed", "Main", "t [s]", "rad/s", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 100.0 }),
        }
    }

    crate::define_params! {
        pub struct MotorAngleParams {
            angle: func("Angle", "Main", "t [s]", "rad", FnSpec::Sine { amp: 0.5, freq: 1.0, phase: 0.0, offset: 0.0 }),
        }
    }

    crate::define_params! {
        pub struct TorqueSourceParams {
            torque: func("Torque", "Main", "t [s]", "N·m", FnSpec::Const { v: 10.0 })
                .when("@study", TIME_STUDIES),
        }
    }

    crate::define_params! {
        pub struct EngineParams {
            curve: func("Torque curve", "Main", "ω [rad/s]", "N·m", FnSpec::Table { pts: vec![[-100.0, 0.0], [0.0, 150.0], [200.0, 300.0], [400.0, 320.0], [600.0, 250.0], [700.0, 0.0]] })
                .help("Full-load torque as a function of crankshaft speed"),
            throttle: func("Throttle", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
                .help("0 to 1"),
        }
    }

    crate::define_params! {
        #[allow(dead_code)]
        pub struct PlanetaryParams {
            sizing: choice("Sizing", "Main", GEAR_SIZING_PLANETARY, "Module & teeth"),
            tooth_form: choice("Tooth form", "Main", GEAR_TOOTH_FORMS_CYL, "Spur"),
            teeth_sun: int("Teeth sun", "Main", 24)
                .when("sizing", &["Module & teeth"])
                .help("Number of teeth of the sun gear (with z_ring fixes z_planet = (z_ring − z_sun)/2 and Willis ratio t0 = −z_ring / z_sun)."),
            teeth_ring: int("Teeth ring", "Main", 60)
                .when("sizing", &["Module & teeth"])
                .help("Number of teeth of the internal ring gear."),
            n_planets: int("Number of planets", "Main", 3)
                .when("sizing", &["Module & teeth"])
                .help("Number of equally spaced planet gears (assembly condition: (z_sun + z_ring) divisible by n_planets)."),
            module_mm: num("Normal module m_n", "Main", "mm", 2.5)
                .when("sizing", &["Module & teeth"])
                .help(MODULE_HELP),
            t0: num("Ordinary ratio", "Main", "-", -2.5)
                .when("sizing", &["Ordinary ratio t0"])
                .help("Willis ordinary speed ratio t0 = ω_sun / ω_ring with the carrier held (ω_sun = (1 − t0)·ω_carrier + t0·ω_ring; −Z_ring / Z_sun for a standard internal-ring epicyclic set, must not equal 1)"),
            pressure_angle_deg: num("Normal pressure angle α_n", "Main", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Main", "deg", 0.0)
                .when("tooth_form", GEAR_ANGLED_FORMS_CYL)
                .help(HELIX_HELP),
            face_width_mm: num("Face width b", "Main", "mm", 22.0).help(FACE_WIDTH_HELP),
            profile_shift_a: num("Sun profile shift (x_s)", "Main", "-", 0.0),
            profile_shift_b: num("Planet profile shift (x_p)", "Main", "-", 0.0),
            profile_shift_ring: num("Ring profile shift (x_r)", "Main", "-", 0.0),
            ha_star: num("Addendum factor h_a*", "Main", "-", 1.0),
            hf_star: num("Dedendum factor h_f*", "Main", "-", 1.25),
            rho_fp_star: num("Root fillet factor ρ_fp*", "Main", "-", 0.38),
            backlash_mm: num("Backlash j_t", "Main", "mm", 0.0),
            eta: num("Mesh efficiency η", "Losses", "-", 1.0)
                .help("Carrier-frame rolling mesh efficiency η in (0, 1]; 1.0 = ideal lossless planetary set. When η < 1, internal mesh drag acts between sun and carrier and feeds loss power into the optional 'heat' interface."),
            show_3d_preview: choice("3D gear preview", "Visualization", GEAR_PREVIEW_MODES, "Auto (when no 3D parts)")
                .help(GEAR_PREVIEW_HELP),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
            microgeometry: boolean("Specify flank microgeometry", "Microgeometry", false).help(MICROGEOM_HELP),
            tip_relief_um: num("Sun tip relief C_a1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_b_um: num("Planet tip relief C_a2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            tip_relief_len_frac: num("Tip relief length fraction", "Microgeometry", "-", 0.25)
                .when("microgeometry", &["true"]),
            tip_relief_exp: num("Tip relief exponent", "Microgeometry", "-", 1.5)
                .when("microgeometry", &["true"]),
            root_relief_um: num("Sun root relief C_f1", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            root_relief_b_um: num("Planet root relief C_f2", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            profile_crowning_um: num("Profile crowning C_α", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            lead_crowning_um: num("Lead crowning C_β", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            end_relief_um: num("End relief C_end", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            helix_slope_um: num("Helix slope mod C_Hβ", "Microgeometry", "µm", 0.0)
                .when("microgeometry", &["true"]),
            misalignment_mrad: num("Mesh misalignment γ", "Microgeometry", "mrad", 0.0)
                .when("microgeometry", &["true"]),
            tip_chamfer_mm: num("Tip chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
            edge_chamfer_mm: num("Face edge chamfer", "Microgeometry", "mm", 0.0)
                .when("microgeometry", &["true"]),
        }
    }

    crate::define_params! {
        pub struct TorqueConverterParams {
            capacity: func("Capacity factor K(SR)", "Main", "speed ratio", "rad/s/√(N·m)", FnSpec::Table { pts: vec![[0.0, 15.0], [0.25, 15.0], [0.5, 15.5], [0.75, 17.0], [0.9, 26.0], [1.0, 1000.0]] }),
            torque_ratio: func("Torque ratio TR(SR)", "Main", "speed ratio", "-", FnSpec::Table { pts: vec![[0.0, 2.0], [0.25, 1.8], [0.5, 1.5], [0.75, 1.15], [1.0, 1.0]] }),
            visc_drag: num("Viscous churning drag", "Thermal", "N·m·s/rad", 0.0)
                .help("Optional oil-churning viscous drag coefficient c_visc [N·m·s/rad] between impeller and turbine (0 = disabled)."),
            visc_beta: num("Oil viscosity exponent β", "Thermal", "K", 0.0)
                .help("Arrhenius oil viscosity exponent β [K] in μ(T)/μ_ref = exp(β·(1/T − 1/T_ref)); 0 = constant viscosity."),
            visc_t_ref: num("Oil reference temperature", "Thermal", "K", 353.15)
                .help("Reference oil temperature T_ref [K] for viscous churning drag."),
        }
    }

    crate::define_params! {
        pub struct PointProbeParams {
            point: vec3("Point (body frame)", "Main", "m", [0.0; 3]),
        }
    }

    crate::define_params! {
        pub struct RelativeProbeParams {
            pa: vec3("Point on A (body frame)", "Main", "m", [0.0; 3]),
            pb: vec3("Point on B (body frame)", "Main", "m", [0.0; 3]),
        }
    }

    crate::define_params! {
        pub struct BeamStressParams {
            t_skip: num("Ignore until", "Main", "s", 0.0)
                .help("Initial transient (settling) during which the stress is reported as zero."),
        }
    }
}

/// Rigidly joins owner `t` to the primary frame of its connection node.
pub(super) fn attach(cx: &mut Ctx, primary: FrameRef, t: &Target) -> Result<(), String> {
    match (primary, t) {
        (FrameRef::Ground, Target::Ground) => {}
        (FrameRef::Ground | FrameRef::Body(_), Target::Body(_)) | (FrameRef::Body(_), Target::Ground) => {
            let (a, bb) = match (primary, t) {
                (FrameRef::Body(x), Target::Ground) => (FrameRef::Ground, FrameRef::Body(x)),
                (_, Target::Body(y)) => (primary, FrameRef::Body(*y)),
                _ => unreachable!(),
            };
            let pos = match bb {
                FrameRef::Body(i) => {
                    let s = cx.sim.body_get(i);
                    [s[0], s[1], s[2]]
                }
                _ => [0.0; 3],
            };
            cx.sim.joint_add(5, a, bb, pos, [0.0, 0.0, 1.0], pos)?;
        }
        (FrameRef::Ground, Target::Node(n, _)) => cx.sim.node_fix(*n, true),
        (FrameRef::Body(b), Target::Node(n, _)) => {
            cx.sim.node_attach(*n, b)?;
        }
        (FrameRef::Node(n), Target::Node(m, _)) => {
            cx.sim.node_weld(n, *m)?;
        }
        (FrameRef::Ground | FrameRef::Body(_), Target::Set(s)) => {
            if s.scalar {
                return Err("scalar-field parts (Tetra 4_P) have no displacements and cannot be supported or attached".into());
            }
            if let Some(m) = s.mp {
                match primary {
                    FrameRef::Ground => cx.sim.mp_nodes_bc(m, &s.nodes, 0, 0.0, -1)?,
                    FrameRef::Body(b) => cx.sim.mp_nodes_bc(m, &s.nodes, 2, b as f64, -1)?,
                    _ => {}
                }
            } else {
                for n in &s.nodes {
                    match primary {
                        FrameRef::Ground => cx.sim.node_fix(*n, true),
                        FrameRef::Body(b) => {
                            cx.sim.node_attach(*n, b)?;
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => return Err("these two parts (finite element nodes, node sets or a body in this combination) cannot be welded directly: add a rigid body and wire both parts to its frame interface".into()),
    }
    Ok(())
}

/// Location (and axis) of a joint-like connector between frames a and b.
fn resolve_location(
    cx: &mut Ctx,
    p: &P,
    iface_a: &str,
    iface_b: &str,
    a: FrameRef,
    b: FrameRef,
    default_axis: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), String> {
    let ea = cx.extent(a);
    let eb = cx.extent(b);
    let loc = params::LocationParams::try_read(p)?;
    let anc_a = cx.connector_anchors.get(&(p.comp.id, iface_a.to_string())).copied();
    let anc_b = cx.connector_anchors.get(&(p.comp.id, iface_b.to_string())).copied();
    let pos = match loc.loc_mode.as_str() {
        "Absolute" => loc.pos,
        "Relative to A" => add(ea.pos, qrot(ea.quat, loc.offset)),
        "Relative to B" => add(eb.pos, qrot(eb.quat, loc.offset)),
        "Interface" => match (anc_a, anc_b) {
            (Some((pa, _)), Some((pb, _))) => scale(add(pa, pb), 0.5),
            (Some((pa, _)), None) => pa,
            (None, Some((pb, _))) => pb,
            (None, None) => auto_location(a, b, &ea, &eb),
        },
        _ => match (anc_a, anc_b) {
            (Some((pa, _)), Some((pb, _))) => scale(add(pa, pb), 0.5),
            (Some((pa, _)), None) => pa,
            (None, Some((pb, _))) => pb,
            (None, None) => auto_location(a, b, &ea, &eb),
        },
    };
    let axis =
        if p.comp.params.contains_key("axis") || library::def(&p.comp.kind).and_then(|d| d.param("axis")).is_some() {
            let la = params::LocationAxisParams::try_read(p)?;
            match la.axis_mode.as_str() {
                "In A frame" => qrot(ea.quat, la.axis),
                "In B frame" => qrot(eb.quat, la.axis),
                _ => la.axis,
            }
        } else {
            anc_a.and_then(|(_, ax)| ax).or_else(|| anc_b.and_then(|(_, ax)| ax)).unwrap_or(default_axis)
        };
    Ok((pos, axis))
}

/// Smart default location of a joint between two parts.
fn auto_location(a: FrameRef, b: FrameRef, ea: &Extent, eb: &Extent) -> [f64; 3] {
    match (a, b) {
        (FrameRef::Node(_), _) => ea.pos,
        (_, FrameRef::Node(_)) => eb.pos,
        (FrameRef::Ground, FrameRef::Ground) => [0.0; 3],
        (FrameRef::Ground, _) => eb.pos,
        (_, FrameRef::Ground) => ea.pos,
        _ => {
            // center of the overlap of the two bounding boxes, or the midpoint of their closest points
            let mut p = [0.0; 3];
            for k in 0..3 {
                let lo = ea.lo[k].max(eb.lo[k]);
                let hi = ea.hi[k].min(eb.hi[k]);
                p[k] = if lo <= hi {
                    0.5 * (lo + hi)
                } else if ea.hi[k] < eb.lo[k] {
                    0.5 * (ea.hi[k] + eb.lo[k])
                } else {
                    0.5 * (eb.hi[k] + ea.lo[k])
                };
            }
            p
        }
    }
}

/// Two-point connectors (springs, rods, actuators).
fn two_points(cx: &mut Ctx, p: &P, a: FrameRef, b: FrameRef) -> Result<([f64; 3], [f64; 3]), String> {
    let ea = cx.extent(a);
    let eb = cx.extent(b);
    let tp = params::TwoPointParams::try_read(p)?;
    Ok(match tp.pt_mode.as_str() {
        "Relative to parts" => (add(ea.pos, qrot(ea.quat, tp.pa)), add(eb.pos, qrot(eb.quat, tp.pb))),
        "Part origins" => (ea.pos, eb.pos),
        _ => (tp.pa, tp.pb),
    })
}

type RefFn<'a> = dyn Fn(&str) -> Option<Ref> + 'a;

pub(super) fn connector(
    cx: &mut Ctx,
    comp: &crate::model::Component,
    def: &library::CompDef,
    p: &P,
    rf: &RefFn,
    veh_terrain: &mut Vec<i32>,
) -> Result<(), String> {
    let name = comp.name.as_str();
    let frame = |cx: &mut Ctx, interface: &str| -> Result<FrameRef, String> {
        match rf(interface) {
            Some(r) => cx.frame_of(&r),
            None => Ok(FrameRef::Ground),
        }
    };
    let body = |cx: &mut Ctx, interface: &str| -> Result<i32, String> {
        let f = frame(cx, interface)?;
        match f {
            FrameRef::Node(n) => {
                // joints of rotational nodes on body-only items go through a spider body
                let q = cx.sim.node_get(n);
                let b = cx.aux_body([q[0], q[1], q[2]])?;
                cx.sim.node_attach(n, b)?;
                Ok(b)
            }
            f => Ok(f.body_id().unwrap()),
        }
    };
    let shaft = |interface: &str| -> Option<i32> {
        match rf(interface) {
            Some(Ref::Shaft(s)) => Some(s),
            _ => None,
        }
    };
    // further Chrono classes (lock links, driveline motors, feeder, inertia loads)
    match def.kind {
        "slope_clamp" => {
            let sc = params::SlopeClampParams::try_read(p)?;
            let nodes = match rf("to") {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'to' to an ANCF beam / cable end or shell connection area".into()),
            };
            let body = match rf("frame") {
                Some(Ref::Frame(FrameRef::Body(b))) => b,
                _ => -1,
            };
            let dir = if sc.dir_mode.starts_with("Direction") { Some(sc.dir) } else { None };
            let k = cx.sim.node_slope_add(&nodes, body, dir)?;
            cx.log.push(format!("{name}: {k} slope constraint(s)"));
            let q = cx.sim.node_get(nodes[0]);
            cx.visuals.push(Visual::Marker {
                at: Anchor { body: -1, local: [q[0], q[1], q[2]] },
                comp: comp.id,
                name: name.into(),
                kind: '⊾',
            });
            return Ok(());
        }
        "node_face_tie" => {
            let nodes_ref = rf("nodes");
            let faces = match rf("faces") {
                Some(Ref::Set(s)) if !s.facets.is_empty() => s,
                _ => return Err("connect 'faces' to a surface connection area of a solid or shell part".into()),
            };
            let gap = params::NodeFaceTieParams::try_read(p)?.max_gap;
            // multiphysics solids (thermo-elastic and the like) keep their nodes in a field of their own: the tie
            // goes through the field constraint (`mp_tie_node_face`) with the barycentric weights of the projection
            match (&nodes_ref, faces.mp) {
                (Some(Ref::Set(ns)), Some(_)) if ns.mp.is_some() => {
                    let tied = mp_node_face_tie(cx, ns, &faces, gap)?;
                    cx.log.push(format!("{name}: {tied} multiphysics node(s) tied to faces"));
                    return Ok(());
                }
                (Some(Ref::Set(ns)), None) if ns.mp.is_some() => {
                    return Err("'nodes' is a multiphysics solid but 'faces' is not: tie a multiphysics part only to \
                                another multiphysics part"
                        .into());
                }
                (_, Some(_)) => {
                    return Err("'faces' is a multiphysics solid but 'nodes' is not: tie a multiphysics part only to \
                                another multiphysics part"
                        .into());
                }
                _ => {}
            }
            let nodes = match nodes_ref {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'nodes' to an FE connection area".into()),
            };
            let pos = |cx: &mut Ctx, n: i32| {
                let q = cx.sim.node_get(n);
                [q[0], q[1], q[2]]
            };
            let tris: Vec<[i32; 3]> = faces
                .facets
                .iter()
                .flat_map(|(f, _)| {
                    if f.len() >= 4 {
                        vec![[f[0], f[1], f[2]], [f[0], f[2], f[3]]]
                    } else if f.len() == 3 {
                        vec![[f[0], f[1], f[2]]]
                    } else {
                        vec![]
                    }
                })
                .collect();
            let tri_pos: Vec<[[f64; 3]; 3]> =
                tris.iter().map(|t| [pos(cx, t[0]), pos(cx, t[1]), pos(cx, t[2])]).collect();
            let mut tied = 0;
            for n in nodes {
                let x = pos(cx, n);
                let best = tri_pos
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !tris[*i].contains(&n))
                    .map(|(i, t)| (i, point_tri_dist(x, t)))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                if let Some((i, d)) = best
                    && d <= gap
                {
                    cx.sim.node_face_tie(n, tris[i])?;
                    tied += 1;
                }
            }
            if tied == 0 {
                return Err(format!("no node is within {gap} m of the other surface"));
            }
            cx.log.push(format!("{name}: {tied} node(s) tied to faces"));
            return Ok(());
        }
        "fe_cyclic_tie" => {
            let ms = match rf("master") {
                Some(Ref::Set(s)) => s,
                _ => return Err("connect 'master' to a sector face connection area of an fe_solid".into()),
            };
            let ss = match rf("slave") {
                Some(Ref::Set(s)) => s,
                _ => return Err("connect 'slave' to the matching sector face connection area of an fe_solid".into()),
            };
            if ms.scalar || ss.scalar {
                return Err("fe_cyclic_tie cannot act on scalar-field parts".into());
            }
            if ms.mp.is_some() != ss.mp.is_some() {
                return Err(
                    "fe_cyclic_tie requires both 'master' and 'slave' to be standard FEA or both multiphysics FE solids"
                        .into(),
                );
            }
            let cp = params::FeCyclicTieParams::try_read(p)?;
            let alen = norm(cp.axis);
            if !(alen > 1e-12 && alen.is_finite()) {
                return Err(format!("{name}: cyclic symmetry requires a nonzero rotation axis"));
            }
            if !(cp.tol > 0.0 && cp.tol.is_finite()) {
                return Err(format!("{name}: matching tolerance must be positive"));
            }
            let a = scale(cp.axis, 1.0 / alen);
            let theta = cp.angle_deg.to_radians();
            let (s_ang, c_ang) = theta.sin_cos();
            let omc = 1.0 - c_ang;
            // Rodrigues rotation matrix R(a, theta) in row-major order:
            //   R v = cos(theta) v + sin(theta) (a x v) + (1 - cos(theta)) (a . v) a
            let rot9: [f64; 9] = [
                c_ang + omc * a[0] * a[0],
                omc * a[0] * a[1] - s_ang * a[2],
                omc * a[0] * a[2] + s_ang * a[1],
                omc * a[1] * a[0] + s_ang * a[2],
                c_ang + omc * a[1] * a[1],
                omc * a[1] * a[2] - s_ang * a[0],
                omc * a[2] * a[0] - s_ang * a[1],
                omc * a[2] * a[1] + s_ang * a[0],
                c_ang + omc * a[2] * a[2],
            ];
            let rot_pt = |pt: [f64; 3]| -> [f64; 3] {
                let d = sub(pt, cp.origin);
                let rd = [
                    rot9[0] * d[0] + rot9[1] * d[1] + rot9[2] * d[2],
                    rot9[3] * d[0] + rot9[4] * d[1] + rot9[5] * d[2],
                    rot9[6] * d[0] + rot9[7] * d[1] + rot9[8] * d[2],
                ];
                add(cp.origin, rd)
            };
            // Orthonormal radial basis (e1, e2) perpendicular to `a` for shared centerline nodes.
            let seed = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let e1_raw = cross(a, seed);
            let e1 = scale(e1_raw, 1.0 / norm(e1_raw));
            let e2 = cross(a, e1);

            let mut used_slave = vec![false; ss.nodes.len()];
            let mut seen_master = std::collections::HashSet::new();
            let mut items = Vec::new();
            let mut tied = 0usize;
            let mut axis_nodes = 0usize;
            let mut min_dist = f64::INFINITY;
            for (&mn, &mp_pos) in ms.nodes.iter().zip(&ms.pos) {
                if !seen_master.insert(mn) {
                    continue;
                }
                let target = rot_pt(mp_pos);
                let mut best_j: Option<usize> = None;
                let mut best_d = f64::INFINITY;
                for (j, &sp_pos) in ss.pos.iter().enumerate() {
                    if used_slave[j] {
                        continue;
                    }
                    let d = norm(sub(sp_pos, target));
                    if d < best_d {
                        best_d = d;
                        best_j = Some(j);
                    }
                }
                if best_d < min_dist {
                    min_dist = best_d;
                }
                let Some(j) = best_j else { continue };
                if best_d > cp.tol {
                    continue;
                }
                used_slave[j] = true;
                let sn = ss.nodes[j];
                if mn == sn && ms.mp == ss.mp {
                    // Shared node on the rotation axis: (I - R) u = 0 has rank 2 (pins radial DOFs,
                    // leaves axial displacement along `a` free).
                    if (1.0 - c_ang).abs() > 1e-10 {
                        match ms.mp {
                            Some(m) => {
                                items.push(cx.sim.mp_node_plane_roller_add(m, mn, e1)?);
                                items.push(cx.sim.mp_node_plane_roller_add(m, mn, e2)?);
                            }
                            None => {
                                items.push(cx.sim.fea_node_plane_roller_add(mn, e1)?);
                                items.push(cx.sim.fea_node_plane_roller_add(mn, e2)?);
                            }
                        }
                        axis_nodes += 1;
                    }
                } else {
                    let id = match (ms.mp, ss.mp) {
                        (Some(mm), Some(sm)) => cx.sim.mp_node_cyclic_tie_add(mm, mn, sm, sn, rot9)?,
                        (None, None) => cx.sim.fea_node_cyclic_tie_add(mn, sn, rot9)?,
                        _ => unreachable!(),
                    };
                    items.push(id);
                    tied += 1;
                }
            }
            if tied == 0 && axis_nodes == 0 {
                return Err(format!(
                    "{name}: no node pairs matched within tol = {} m (closest rotated master-to-slave distance was {:.3e} m; check angle_deg sign, axis, and origin)",
                    cp.tol, min_dist
                ));
            }
            cx.log.push(format!(
                "{name}: {tied} cyclic node pair(s) tied ({axis_nodes} centerline node(s) pinned radially)"
            ));
            cx.ch(name, "tied node pairs", "-", Probe::Value(tied as f64));
            cx.support_channels(name, &items, &[], None, false)?;
            cx.visuals.push(Visual::Marker {
                at: Anchor { body: -1, local: scale(add(ms.center, ss.center), 0.5) },
                comp: comp.id,
                name: name.into(),
                kind: '↻',
            });
            return Ok(());
        }
        "beam_sleeve" => {
            let nodes = match rf("beam") {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'beam' to an IGA beam part (e.g. its 'all nodes' area)".into()),
            };
            let body = match rf("body") {
                Some(Ref::Frame(FrameRef::Body(b))) => b,
                _ => -1,
            };
            let pos = params::BeamSleeveParams::try_read(p)?.pos;
            let id = cx.sim.beam_sleeve_add(&nodes, body, pos)?;
            cx.reaction_channels(name, id, true);
            let an =
                if body >= 0 { cx.anchor(FrameRef::Body(body), pos) } else { Some(Anchor { body: -1, local: pos }) };
            if let Some(an) = an {
                cx.visuals.push(Visual::Joint { at: an, axis: [1.0, 0.0, 0.0], comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "joint_brake" | "clearance_joint" => {
            let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", a, b, [0.0, 0.0, 1.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let id = if def.kind == "joint_brake" {
                let jb = params::JointBrakeParams::try_read(p)?;
                let f = cx.func_live(
                    p.project,
                    comp.id,
                    name,
                    def.kind,
                    "modulation",
                    "Brake",
                    "-",
                    0.0,
                    1.0,
                    false,
                    &jb.modulation,
                )?;
                let hw = mech_heat_wired(p.project, comp.id);
                let (f_use, fn_live_id) = if jb.fade_tc != 0.0 {
                    if cx.interactive {
                        (f, Some(f))
                    } else {
                        let live = cx.sim.function_wrap_live(f)?;
                        (live, Some(live))
                    }
                } else {
                    (f, None)
                };
                let lid = cx.sim.lock_link_add(0, ia, ib, pos, pos, axis, &[jb.tmax, jb.stick], f_use, &[])?;
                if hw || jb.fade_tc != 0.0 {
                    let axis_len = norm(axis).max(1e-12);
                    let axis_u = scale(axis, 1.0 / axis_len);
                    let axis_local_b = if ib >= 0 {
                        let sb = cx.sim.body_get(ib);
                        qrot([sb[3], -sb[4], -sb[5], -sb[6]], axis_u)
                    } else {
                        axis_u
                    };
                    cx.mech_heat.push(MechHeatEntry::new(
                        comp.id,
                        MechHeatKind::JointBrake {
                            item_id: lid,
                            ia,
                            ib,
                            axis_local_b,
                            fn_live_id,
                            base_mod: jb.modulation,
                            fade_tc: jb.fade_tc,
                            fade_t_ref: jb.fade_t_ref,
                            fade_min: jb.fade_min.clamp(0.0, 1.0),
                        },
                    ));
                }
                lid
            } else {
                let cj = params::ClearanceJointParams::try_read(p)?;
                cx.sim.lock_link_add(
                    1,
                    ia,
                    ib,
                    pos,
                    pos,
                    axis,
                    &[cj.clearance, cj.diameter, cj.friction, cj.restitution],
                    -1,
                    &[],
                )?
            };
            cx.reaction_channels(name, id, true);
            cx.resolved.push((comp.id, "joint location".into(), pos));
            if let Some(an) = cx.anchor(FrameRef::Body(ib), pos).or_else(|| cx.anchor(FrameRef::Body(ia), pos)) {
                cx.visuals.push(Visual::Joint { at: an, axis, comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "lin_actuator" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let la = params::LinActuatorParams::try_read(p)?;
            let f = cx.func_live(
                p.project,
                comp.id,
                name,
                def.kind,
                "fn",
                "Displacement",
                "m",
                -1.0,
                1.0,
                true,
                &la.fn_spec,
            )?;
            let id = cx.sim.lock_link_add(2, ia, ib, pa, pb, [0.0, 0.0, 1.0], &[la.offset], f, &[])?;
            cx.reaction_channels(name, id, true);
            if let (Some(a), Some(b)) = (cx.anchor(FrameRef::Body(ia), pa), cx.anchor(FrameRef::Body(ib), pb)) {
                cx.visuals.push(Visual::Link { a, b, style: LinkStyle::Actuator, comp: comp.id, l0: 0.0, r: 0.0 });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: b, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "point_spline" | "trajectory" => {
            let (pa, points_text, traj_fn) = if def.kind == "point_spline" {
                let ps = params::PointSplineParams::try_read(p)?;
                (ps.pa, ps.points, None)
            } else {
                let tr = params::TrajectoryParams::try_read(p)?;
                (tr.pa, tr.points, Some(tr.fn_spec))
            };
            let pts = parse_points(&points_text);
            if pts.len() < 2 {
                return Err("the curve needs at least two points".into());
            }
            let (ia, ib) = (body(cx, "A (follower)")?, body(cx, "B (curve)")?);
            let (ty, f) = if let Some(spec) = traj_fn {
                (
                    4,
                    cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        def.kind,
                        "fn",
                        "Trajectory s(t)",
                        "-",
                        0.0,
                        1.0,
                        true,
                        &spec,
                    )?,
                )
            } else {
                (3, -1)
            };
            let id = cx.sim.lock_link_add(ty, ia, ib, pa, pa, [0.0, 0.0, 1.0], &[], f, &pts)?;
            cx.reaction_channels(name, id, true);
            for w in pts.windows(2) {
                if let (Some(a), Some(b)) = (cx.anchor(FrameRef::Body(ib), w[0]), cx.anchor(FrameRef::Body(ib), w[1])) {
                    cx.visuals.push(Visual::Link { a, b, style: LinkStyle::Rod, comp: comp.id, l0: 0.0, r: 0.0 });
                }
            }
            if let Some(an) = cx.anchor(FrameRef::Body(ia), pa) {
                cx.visuals.push(Visual::Joint { at: an, axis: [0.0, 0.0, 1.0], comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            for q in &pts {
                cx.add_point(*q);
            }
            return Ok(());
        }
        "motor_driveline" | "motor_driveline_lin" => {
            let lin = def.kind == "motor_driveline_lin";
            let (pa, pb) = if lin { ("slider", "guide") } else { ("rotor", "stator") };
            let (a, b) = (frame(cx, pa)?, frame(cx, pb)?);
            let (pos, axis) =
                resolve_location(cx, p, pa, pb, a, b, if lin { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] })?;
            let (s1, s2, s3) = if lin {
                (
                    shaft("slider shaft").unwrap_or(-1),
                    shaft("guide shaft").unwrap_or(-1),
                    shaft("guide rot. shaft").unwrap_or(-1),
                )
            } else {
                (shaft("rotor shaft").unwrap_or(-1), shaft("stator shaft").unwrap_or(-1), -1)
            };
            let id = cx.sim.motor_driveline_add(lin, a, b, pos, axis, s1, s2, s3)?;
            let (q, v, t) = if lin {
                (("position", "m"), ("speed", "m/s"), ("force", "N"))
            } else {
                (("angle", "rad"), ("speed", "rad/s"), ("torque", "N·m"))
            };
            cx.ch(name, q.0, q.1, Probe::Item(id, 0));
            cx.ch(name, v.0, v.1, Probe::Item(id, 1));
            cx.ch(name, t.0, t.1, Probe::Item(id, 2));
            cx.resolved.push((comp.id, "motor location".into(), pos));
            if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
                cx.visuals.push(Visual::Joint { at: an, axis, comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "feeder" => {
            cx.has_real_mech_items = true;
            let b = body(cx, "body")?;
            let fp = params::FeederParams::try_read(p)?;
            let (v, w) = (fp.v, fp.w);
            cx.sim.feeder_add(b, fp.pos, [v[0], v[1], v[2], w[0], w[1], w[2]])?;
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("vibration velocity {l}"), "m/s", Probe::Value(v[k]));
            }
            cx.ch(name, "vibration speed |v|", "m/s", Probe::Value(norm(v)));
            cx.ch(name, "vibration angular speed |ω|", "rad/s", Probe::Value(norm(w)));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(b, 3 + k));
            }
            cx.ch(name, "contact force |F|", "N", Probe::BodyExt(b, 20));
            if let Some(an) = cx.anchor(FrameRef::Body(b), fp.pos) {
                cx.visuals.push(Visual::Marker { at: an, comp: comp.id, name: name.into(), kind: '≋' });
            }
            return Ok(());
        }
        "added_inertia" => {
            let b = body(cx, "body")?;
            let ai = params::AddedInertiaParams::try_read(p)?;
            cx.sim.body_inertia_add(b, ai.offset, ai.mass, ai.ixx, ai.ixy)?;
            // the added mass and the inertia force it adds (−m·a of the body)
            let m = ai.mass;
            cx.ch(name, "added mass", "kg", Probe::Value(m));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("inertia force {l}"), "N", Probe::Scaled(Arc::new(Probe::Body(b, 13 + k)), -m));
            }
            return Ok(());
        }
        "hydro_added_mass" => {
            let b = body(cx, "body")?;
            let hm = params::HydroAddedMassParams::try_read(p)?;
            let (m, j) = (hm.m, hm.j);
            let body_frame = hm.frame == "Body";
            cx.sim.added_mass_add(b, [m[0], m[1], m[2], j[0], j[1], j[2]], body_frame)?;
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("added mass {l}"), "kg", Probe::Value(m[k]));
            }
            if !body_frame {
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(
                        name,
                        &format!("added-mass force {l}"),
                        "N",
                        Probe::Scaled(Arc::new(Probe::Body(b, 13 + k)), -m[k]),
                    );
                }
            }
            return Ok(());
        }
        _ => {}
    }
    let joint_type = match def.kind {
        "revolute" => Some(if params::JointLimitsParams::read(p).limits { 17 } else { 0 }),
        "spherical" => Some(1),
        "prismatic" => Some(if params::JointLimitsParams::read(p).limits { 18 } else { 2 }),
        "cylindrical" => Some(3),
        "universal" => Some(4),
        "fixed_joint" => Some(5),
        "planar" => Some(7),
        "parallel" => Some(8),
        "orthogonal" => Some(9),
        "distance_z" => Some(10),
        "point_line" => Some(11),
        "point_plane" => Some(12),
        "oldham" => Some(13),
        "rev_prismatic" => Some(14),
        "align" => Some(15),
        "generic_joint" => Some(16),
        _ => None,
    };
    if let Some(jt) = joint_type {
        let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
        let (pos, axis) = resolve_location(cx, p, "A", "B", a, b, [0.0, 0.0, 1.0])?;
        let extra: Vec<f64> = match jt {
            10 => vec![params::DistanceZParams::try_read(p)?.distance],
            16 => {
                let gj = params::GenericJointParams::try_read(p)?;
                [gj.cx, gj.cy, gj.cz, gj.crx, gj.cry, gj.crz].iter().map(|b| *b as i32 as f64).collect()
            }
            // universal joint: shaft direction of B (absolute; zero = both cross arms normal to the axis)
            4 => params::UniversalJointParams::try_read(p)?.axis_b.to_vec(),
            // orthogonal axes: axis of B (absolute; zero = X axis of the joint frame)
            9 => params::UniversalJointParams::try_read(p)?.axis_b.to_vec(),
            17 | 18 => {
                let lp = params::JointLimitsParams::try_read(p)?;
                let (lo, hi) = (lp.lim_min, lp.lim_max);
                if lo > hi {
                    return Err(format!("{name}: the lower limit is above the upper limit"));
                }
                vec![lo, hi]
            }
            _ => vec![],
        };
        let id = cx.sim.joint_add_x(jt, a, b, pos, axis, pos, &extra)?;
        cx.reaction_channels(name, id, true);
        // Split constraint violation into translational [m] and rotational [rad] diagnostic
        // channels where the constrained joint-frame DOFs are unambiguous (keeping the legacy
        // combined `constraint violation` channel for backward compatibility).
        let (t_mask, r_mask): ([bool; 3], [bool; 3]) = match jt {
            0 | 17 => ([true, true, true], [true, true, false]),        // revolute
            1 => ([true, true, true], [false, false, false]),           // spherical
            2 | 18 => ([true, true, false], [true, true, true]),        // prismatic
            3 => ([true, true, false], [true, true, false]),            // cylindrical
            4 => ([true, true, true], [false, false, false]),           // universal (trans only)
            5 => ([true, true, true], [true, true, true]),              // fixed_joint
            7 => ([false, false, true], [true, true, false]),           // planar
            8 => ([false, false, false], [true, true, false]),          // parallel
            11 => ([false, true, true], [false, false, false]),         // point_line (free along X)
            12 => ([false, false, true], [false, false, false]),        // point_plane
            13 => ([false, false, true], [true, true, true]),           // oldham
            15 => ([false, false, false], [true, true, true]),          // align
            16 => (
                [extra[0] != 0.0, extra[1] != 0.0, extra[2] != 0.0],
                [extra[3] != 0.0, extra[4] != 0.0, extra[5] != 0.0],
            ),
            _ => ([false; 3], [false; 3]),
        };
        let t_probes: Vec<Probe> =
            (0..3).filter(|&k| t_mask[k]).map(|k| Probe::Item(id, 7 + k)).collect();
        if !t_probes.is_empty() {
            cx.ch(name, "translational constraint violation", "m", Probe::Norm(Arc::new(t_probes)));
        }
        let r_probes: Vec<Probe> =
            (0..3).filter(|&k| r_mask[k]).map(|k| Probe::Item(id, 10 + k)).collect();
        if !r_probes.is_empty() {
            cx.ch(name, "rotational constraint violation", "rad", Probe::Norm(Arc::new(r_probes)));
        }
        cx.resolved.push((comp.id, "joint location".into(), pos));
        if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
            let first = cx.anchor(a, pos);
            cx.visuals.push(match (crate::mechviz::glyph::GlyphKind::of(def.kind), first) {
                (Some(gk), Some(first)) => Visual::Glyph {
                    at: an,
                    first,
                    glyph: crate::mechviz::glyph::Glyph::joint(gk, axis),
                    comp: comp.id,
                    name: name.into(),
                },
                _ => Visual::Joint { at: an, axis, comp: comp.id, name: name.into() },
            });
            cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
        }
        return Ok(());
    }
    match def.kind {
        "distance" | "rev_sph" | "rev_trans" => {
            let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, a, b)?;
            let (ty, axis, extra) = match def.kind {
                "distance" => (6, [0.0, 0.0, 1.0], vec![]),
                "rev_sph" => (19, params::RevSphParams::try_read(p)?.axis, vec![]),
                _ => {
                    let rt = params::RevTransParams::try_read(p)?;
                    (20, rt.axis, rt.dir_x.to_vec())
                }
            };
            let id = cx.sim.joint_add_x(ty, a, b, pa, axis, pb, &extra)?;
            cx.reaction_channels(name, id, false);
            if ty == 6 {
                cx.ch(name, "distance", "m", Probe::Item(id, 6));
                cx.ch(name, "translational constraint violation", "m", Probe::Item(id, 13));
            }
            cx.resolved.push((comp.id, "point A".into(), pa));
            cx.resolved.push((comp.id, "point B".into(), pb));
            if let (Some(x), Some(y)) = (cx.anchor(a, pa), cx.anchor(b, pb)) {
                cx.visuals.push(Visual::Link { a: x, b: y, style: LinkStyle::Rod, comp: comp.id, l0: 0.0, r: 0.0 });
            }
        }
        "tsda" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let tp = params::TsdaParams::try_read(p)?;
            let hw = mech_heat_wired(p.project, comp.id);
            let need_temp_c = tp.c_temp_tc != 0.0;
            let fid_base = if tp.force != (FnSpec::Const { v: 0.0 }) || crate::control::drives(p.project, name, "force")
            {
                cx.func_live(
                    p.project,
                    comp.id,
                    name,
                    def.kind,
                    "force",
                    "Actuator force",
                    "N",
                    -100.0,
                    100.0,
                    false,
                    &tp.force,
                )?
            } else if need_temp_c {
                cx.func(&tp.force)?
            } else {
                cx.func_or(&tp.force, 0.0)?
            };
            let (fid, fn_live_id) = if need_temp_c {
                if cx.interactive && (tp.force != (FnSpec::Const { v: 0.0 }) || crate::control::drives(p.project, name, "force")) {
                    (fid_base, Some(fid_base))
                } else {
                    let live = cx.sim.function_wrap_live(fid_base)?;
                    (live, Some(live))
                }
            } else {
                (fid_base, None)
            };
            let fd = if tp.law == "Nonlinear table" { cx.func(&tp.f_defl)? } else { -1 };
            let id = cx.sim.tsda_add(ia, ib, pa, pb, tp.k, tp.c, tp.l0, fid, fd)?;
            if hw || need_temp_c {
                cx.mech_heat.push(MechHeatEntry::new(
                    comp.id,
                    MechHeatKind::SpringDamper {
                        item_id: id,
                        c0: tp.c.max(0.0),
                        c_temp_tc: tp.c_temp_tc,
                        c_t_ref: tp.c_t_ref,
                        fn_live_id,
                        base_act: tp.force,
                    },
                ));
            }
            cx.ch(name, "length", "m", Probe::Item(id, 0));
            cx.ch(name, "length rate", "m/s", Probe::Item(id, 1));
            cx.ch(name, "force", "N", Probe::Item(id, 2));
            cx.ch(name, "deflection", "m", Probe::Item(id, 3));
            cx.resolved.push((comp.id, "point A".into(), pa));
            cx.resolved.push((comp.id, "point B".into(), pb));
            let x = Anchor { body: ia, local: anchor_local(cx, ia, pa) };
            let y = Anchor { body: ib, local: anchor_local(cx, ib, pb) };
            cx.visuals.push(Visual::Link {
                a: x,
                b: y,
                style: LinkStyle::Spring,
                comp: comp.id,
                l0: tp.l0.max(0.0),
                r: 0.0,
            });
        }
        "bearing_rolling" | "bearing_journal" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", fa, fb, [1.0, 0.0, 0.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            cx.resolved.push((comp.id, "location".into(), pos));
            let hw = mech_heat_wired(p.project, comp.id);
            let temp_atomic = hw.then(|| Arc::new(AtomicU64::new(293.15_f64.to_bits())));
            let wear_atomic = Arc::new(AtomicU64::new(0.0_f64.to_bits()));
            cx.bearing_clearance_handles.insert(name.to_string(), wear_atomic.clone());
            let law = crate::bearing::comp::law_from_params_with_couplings(
                def.kind,
                p,
                temp_atomic.clone(),
                Some(wear_atomic),
            )?;
            let chans = law.channels();
            let id = cx.sim.bodybody_law_add(ia, ib, pos, axis, law)?;
            for (k, (cname, unit)) in chans.iter().enumerate() {
                cx.ch(name, cname, unit, Probe::Item(id, k));
            }
            if let Some(ta) = temp_atomic {
                let power_idx = if def.kind == "bearing_journal" { 8 } else { 15 };
                cx.mech_heat.push(MechHeatEntry::new(
                    comp.id,
                    MechHeatKind::Bearing { item_id: id, power_idx, temp_atomic: ta },
                ));
            }
            use crate::mechviz::glyph::{Glyph, GlyphKind};
            let (at, first) = (
                Anchor { body: ib, local: anchor_local(cx, ib, pos) },
                Anchor { body: ia, local: anchor_local(cx, ia, pos) },
            );
            cx.visuals.push(Visual::Glyph {
                at,
                first,
                glyph: Glyph::joint(GlyphKind::Bushing, axis),
                comp: comp.id,
                name: name.into(),
            });
        }
        "fe_rbe3" => {
            let set = match rf("nodes") {
                Some(Ref::Set(s)) if s.mp.is_none() && !s.scalar => s,
                Some(Ref::Set(_)) => {
                    return Err(
                        "RBE3 needs translational FE nodes: use a corotational / ANCF solid ('Elastic' physics)".into(),
                    );
                }
                _ => return Err("wire 'nodes' to a face or connection area of an FE part".into()),
            };
            let body = match frame(cx, "ref")? {
                FrameRef::Body(b) => b,
                _ => return Err("wire 'ref' to a rigid body (the reference point of the coupling)".into()),
            };
            let id = cx.sim.rbe3_add(&set.nodes, &[], body)?;
            cx.reaction_channels(name, id, false);
        }
        "fe_rbe2" => {
            let set = match rf("nodes") {
                Some(Ref::Set(s)) if s.mp.is_none() && !s.scalar => s,
                Some(Ref::Set(_)) => return Err("RBE2 needs FE nodes with positions: use a corotational / ANCF solid, a shell or a beam ('Elastic' physics)".into()),
                _ => return Err("wire 'nodes' to a face, edge or connection area of an FE part".into()),
            };
            let body = match frame(cx, "ref")? {
                FrameRef::Body(b) => b,
                _ => return Err("wire 'ref' to a rigid body (the reference point of the coupling)".into()),
            };
            let cm = params::FeRbe2Params::try_read(p)?.cm;
            let mask: [bool; 6] = std::array::from_fn(|k| cm.contains(char::from(b'1' + k as u8)));
            let id = cx.sim.rbe2_add(&set.nodes, Some(mask), body)?;
            cx.reaction_channels(name, id, false);
        }
        "bolt_pretension" => {
            let (sa, sb) = match (rf("a"), rf("b")) {
                (Some(Ref::Set(a)), Some(Ref::Set(b))) if a.mp.is_none() && b.mp.is_none() => (a, b),
                _ => return Err("wire 'a' and 'b' to the two cut faces of corotational / ANCF solid parts".into()),
            };
            let bp = params::BoltPretensionParams::try_read(p)?;
            let fid =
                cx.func_live(p.project, comp.id, name, def.kind, "fn", "Preload", "-", 0.0, 1.0, false, &bp.fn_spec)?;
            let id =
                cx.sim.bolt_pretension_add(&sa.nodes, &sb.nodes, bp.axis, bp.force, fid, bp.t_lock, bp.ref_mass)?;
            cx.ch(name, "section closure", "m", Probe::Item(id, 0));
            cx.ch(name, "bolt force", "N", Probe::Item(id, 2));
        }
        "rsda" | "bushing" | "screw" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", fa, fb, [0.0, 0.0, 1.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            cx.resolved.push((comp.id, "location".into(), pos));
            let mut screw_pitch = 0.0;
            match def.kind {
                "rsda" => {
                    let rp = params::RsdaParams::try_read(p)?;
                    let hw = mech_heat_wired(p.project, comp.id);
                    let need_temp_c = rp.c_temp_tc != 0.0;
                    let fid_base = if rp.torque != (FnSpec::Const { v: 0.0 })
                        || crate::control::drives(p.project, name, "torque")
                    {
                        cx.func_live(
                            p.project,
                            comp.id,
                            name,
                            def.kind,
                            "torque",
                            "Actuator torque",
                            "N·m",
                            -50.0,
                            50.0,
                            false,
                            &rp.torque,
                        )?
                    } else if need_temp_c {
                        cx.func(&rp.torque)?
                    } else {
                        cx.func_or(&rp.torque, 0.0)?
                    };
                    let (fid, fn_live_id) = if need_temp_c {
                        if cx.interactive
                            && (rp.torque != (FnSpec::Const { v: 0.0 })
                                || crate::control::drives(p.project, name, "torque"))
                        {
                            (fid_base, Some(fid_base))
                        } else {
                            let live = cx.sim.function_wrap_live(fid_base)?;
                            (live, Some(live))
                        }
                    } else {
                        (fid_base, None)
                    };
                    let id = cx.sim.rsda_add(ia, ib, pos, axis, rp.k, rp.c, rp.angle0, fid)?;
                    if hw || need_temp_c {
                        cx.mech_heat.push(MechHeatEntry::new(
                            comp.id,
                            MechHeatKind::SpringDamper {
                                item_id: id,
                                c0: rp.c.max(0.0),
                                c_temp_tc: rp.c_temp_tc,
                                c_t_ref: rp.c_t_ref,
                                fn_live_id,
                                base_act: rp.torque,
                            },
                        ));
                    }
                    cx.ch(name, "angle", "rad", Probe::Item(id, 0));
                    cx.ch(name, "angular rate", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "torque", "N·m", Probe::Item(id, 2));
                }
                "bushing" => {
                    let bp = params::BushingParams::try_read(p)?;
                    let ty = if bp.bushing_type.starts_with("Spherical") {
                        1
                    } else if bp.bushing_type.starts_with("Plastic") {
                        2
                    } else if bp.bushing_type.starts_with("Mate") {
                        3
                    } else {
                        0
                    };
                    let (kt, ct, cr) = (bp.kt, bp.ct, bp.cr);
                    // the plastic bushing takes the yield forces in place of the rotational stiffness
                    let kr = if ty == 2 { bp.yield_force } else { bp.kr };
                    let id = cx.sim.bushing_add(
                        ty,
                        ia,
                        ib,
                        pos,
                        axis,
                        [kt[0], kt[1], kt[2], kr[0], kr[1], kr[2]],
                        [ct[0], ct[1], ct[2], cr[0], cr[1], cr[2]],
                    )?;
                    for (k, l) in ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"].iter().enumerate() {
                        cx.ch(
                            name,
                            &format!("bushing {l} (local)"),
                            if k < 3 { "N" } else { "N·m" },
                            Probe::Item(id, k),
                        );
                    }
                }
                _ => {
                    screw_pitch = params::ScrewParams::try_read(p)?.pitch;
                    let id = cx.sim.coupling3d_add(2, ia, ib, pos, axis, &[screw_pitch])?;
                    cx.reaction_channels(name, id, true);
                }
            }
            // drawn as a glyph between the two anchors: the viewer winds the spring, deflects the rubber and turns the nut from
            // the relative motion of the bodies
            {
                use crate::mechviz::glyph::{Glyph, GlyphKind};
                let glyph = match def.kind {
                    "rsda" => Glyph::joint(GlyphKind::Rsda, axis),
                    "bushing" => Glyph::joint(GlyphKind::Bushing, axis),
                    _ => Glyph::screw(axis, screw_pitch),
                };
                let (at, first) = (
                    Anchor { body: ib, local: anchor_local(cx, ib, pos) },
                    Anchor { body: ia, local: anchor_local(cx, ia, pos) },
                );
                cx.visuals.push(Visual::Glyph { at, first, glyph, comp: comp.id, name: name.into() });
            }
        }
        "gear_3d" | "pulley" | "rack_pinion" => {
            let (pa, pb) = if def.kind == "rack_pinion" { ("pinion", "rack") } else { ("A", "B") };
            let (ia, ib) = (body(cx, pa)?, body(cx, pb)?);
            let pair_radii =
                |ra, rb, za, zb| crate::mechviz::teeth::pair_radii(ra, rb, za, zb).map_err(|e| format!("{name}: {e}"));
            let mut shafts: Option<[[f64; 3]; 2]> = None;
            match def.kind {
                "gear_3d" => {
                    use crate::gears::involute::{
                        GearMaterial, ToothForm, solve_mesh_cycle,
                    };
                    use crate::gears::mesh3d::{
                        BevelGearSolidSpec, GearSolidSpec, build_bevel_gear_mesh, build_gear_mesh, meshing_phase_b,
                    };
                    use crate::mechviz::glyph::Glyph;
                    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

                    let gp = params::Gear3dParams::try_read(p)?;
                    let legacy = gear_uses_legacy_sizing(comp, "Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"]);
                    let is_bevel = !legacy && gp.tooth_form == "Bevel";
                    let epicyclic = if is_bevel { false } else { gp.epicyclic };
                    let tf_cyl = gear_effective_tooth_form(comp, gp.beta);
                    let beta_eff_deg = if is_bevel {
                        gp.beta.clamp(-45.0, 45.0)
                    } else if tf_cyl == ToothForm::Spur {
                        0.0
                    } else {
                        gp.beta.clamp(-45.0, 45.0)
                    };
                    let alpha_n_deg = gp.alpha.clamp(10.0, 35.0);
                    let tip_relief_b_um = if comp.params.contains_key("tip_relief_b_um") {
                        gp.tip_relief_b_um
                    } else {
                        gp.tip_relief_um
                    };
                    let micro = build_micro_geometry(
                        crate::gears::nvh::gear_microgeometry_enabled(comp),
                        gp.tip_relief_um,
                        tip_relief_b_um,
                        gp.tip_relief_len_frac,
                        gp.tip_relief_exp,
                        gp.root_relief_um,
                        gp.root_relief_b_um,
                        gp.profile_crowning_um,
                        gp.lead_crowning_um,
                        gp.end_relief_um,
                        gp.helix_slope_um,
                        gp.misalignment_mrad,
                        gp.backlash_mm,
                        gp.tip_chamfer_mm,
                        gp.edge_chamfer_mm,
                    );
                    let mat = GearMaterial {
                        e_pa: (gp.young_gpa.max(1.0)) * 1e9,
                        nu: gp.poisson.clamp(0.05, 0.49),
                        ..GearMaterial::case_hardened_steel()
                    };

                    // Resolve pitch radii, tooth counts, normal module, face width, and working pressure angle
                    let (ra, rb, z1, z2, mn, face_width_m, alpha_link_deg, pair_opt, swapped_internal) = if legacy {
                        let za_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", gp.teeth_a);
                        let zb_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_b", gp.teeth_b);
                        let [ra, rb] = pair_radii(gp.ra, gp.rb, za_in, zb_in)?;
                        let [z1, z2] = crate::mechviz::teeth::draw_counts(ra, rb, za_in, zb_in);
                        let mn = (2.0 * ra * beta_eff_deg.to_radians().cos() / (z1 as f64)).clamp(0.0003, 0.1);
                        let fw = if comp.params.contains_key("face_width_mm") && gp.face_width_mm > 0.0 {
                            (gp.face_width_mm * 1e-3).max(0.002)
                        } else {
                            (10.0 * mn).clamp(0.008, 0.25)
                        };
                        let (pair, swapped) = build_cylindrical_pair(
                            z1,
                            z2,
                            mn,
                            alpha_n_deg,
                            beta_eff_deg,
                            fw,
                            gp.profile_shift_a,
                            gp.profile_shift_b,
                            gp.ha_star,
                            gp.hf_star,
                            gp.rho_fp_star,
                            epicyclic,
                            tf_cyl,
                            mat,
                            micro,
                        );
                        (ra, rb, z1, z2, mn, fw, alpha_n_deg, pair, swapped)
                    } else {
                        let z1 = gp.teeth_a.max(6) as u32;
                        let z2 = gp.teeth_b.max(6) as u32;
                        let mn = (gp.module_mm * 1e-3).max(1e-4);
                        let fw = (gp.face_width_mm * 1e-3).max(0.001);
                        if is_bevel {
                            let r1 = 0.5 * (z1 as f64) * mn;
                            let r2 = 0.5 * (z2 as f64) * mn;
                            (r1, r2, z1, z2, mn, fw, alpha_n_deg, None, false)
                        } else {
                            let (pair, swapped) = build_cylindrical_pair(
                                z1,
                                z2,
                                mn,
                                alpha_n_deg,
                                beta_eff_deg,
                                fw,
                                gp.profile_shift_a,
                                gp.profile_shift_b,
                                gp.ha_star,
                                gp.hf_star,
                                gp.rho_fp_star,
                                epicyclic,
                                tf_cyl,
                                mat,
                                micro,
                            );
                            let mt = mn / beta_eff_deg.to_radians().cos().max(1e-3);
                            let (r1, r2, aw_alpha_deg) = if let Some(ref pr) = pair
                                && let Ok(g) = pr.geometry()
                            {
                                if swapped {
                                    (g.rw2_m, g.rw1_m, g.alpha_wt_rad.to_degrees())
                                } else {
                                    (g.rw1_m, g.rw2_m, g.alpha_wt_rad.to_degrees())
                                }
                            } else {
                                (0.5 * (z1 as f64) * mt, 0.5 * (z2 as f64) * mt, alpha_n_deg)
                            };
                            (r1, r2, z1, z2, mn, fw, aw_alpha_deg, pair, swapped)
                        }
                    };

                    // Herringbone opposing helices cancel axial thrust on ChLinkLockGear
                    let beta_link_deg = if !is_bevel && tf_cyl == ToothForm::Herringbone {
                        0.0
                    } else {
                        beta_eff_deg
                    };

                    let compliant = gp.mesh_mode != "Kinematic (rigid)";
                    let want_tvms = gp.mesh_mode == "Time-varying mesh (TVMS + microgeometry)";
                    let mut data = vec![ra, rb, epicyclic as i32 as f64, alpha_link_deg, beta_link_deg];
                    if gp.shafts == "Absolute points" {
                        data.extend(gp.pos_a);
                        data.extend(gp.pos_b);
                        shafts = Some([gp.pos_a, gp.pos_b]);
                    } else if compliant {
                        // NaN in p[5] signals body-origin shafts while carrying p[11..] compliance payload
                        data.extend([f64::NAN; 6]);
                    }

                    if compliant {
                        let mesh_opt = pair_opt.as_ref().and_then(|pr| {
                            let need_mesh = want_tvms || gp.stiffness_mode == "From geometry & material";
                            if !need_mesh {
                                return None;
                            }
                            let trq = gp.ref_torque_nm.abs().max(1.0);
                            solve_mesh_cycle(pr, trq, 64, 21).ok()
                        });
                        let k_mean = if gp.stiffness_mode == "From geometry & material" {
                            mesh_opt
                                .as_ref()
                                .map(|m| m.mean_stiffness_n_per_m)
                                .filter(|&v| v > 0.0 && v.is_finite())
                                .unwrap_or(gp.k.max(1.0))
                        } else {
                            gp.k.max(1.0)
                        };
                        let c_damp = gp.c.max(0.0);
                        let backlash_m = gp.backlash_mm.max(0.0) * 1e-3;
                        data.push(1.0); // p[11]: compliant
                        data.push(k_mean); // p[12]: k_mean
                        data.push(c_damp); // p[13]: c_damp
                        data.push(backlash_m); // p[14]: backlash_m

                        if want_tvms
                            && let Some(ref mesh) = mesh_opt
                            && let Some((ak, bk, ae, be)) = compute_tvms_harmonics(mesh, ra.max(1e-6), k_mean)
                        {
                            data.push(1.0); // p[15]: has_tvms
                            data.push(z1 as f64); // p[16]: z1
                            for h in 0..3 {
                                data.push(ak[h]);
                                data.push(bk[h]);
                            }
                            for h in 0..3 {
                                data.push(ae[h]);
                                data.push(be[h]);
                            }
                            cx.log.push(format!(
                                "{name}: 3D compliant TVMS mesh enabled (z1={z1}, z2={z2}, β={beta_eff_deg:.1}°, b={:.1} mm, k_mean={k_mean:.2e} N/m, PPTE={:.2} µm)",
                                face_width_m * 1e3,
                                mesh.ppte_m * 1e6
                            ));
                        }
                    }

                    if is_bevel {
                        // Pad to p[29] and pass shaft B axis in body B local frame at p[29..32)
                        while data.len() < 11 {
                            data.push(f64::NAN);
                        }
                        while data.len() < 29 {
                            data.push(0.0);
                        }
                        data.extend(gp.axis_b);
                    }

                    let id = cx.sim.coupling3d_add(0, ia, ib, [0.0; 3], gp.axis, &data)?;
                    if compliant {
                        cx.gear_backlash_handles
                            .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
                    }
                    cx.reaction_channels(name, id, false);
                    cx.ch(name, "contact force", "N", Probe::Item(id, 14));
                    if compliant {
                        cx.ch(name, "mesh stiffness", "N/m", Probe::Item(id, 15));
                    }

                    // Emit shaded 3D solid gear meshes rigidly attached to body A and body B
                    if gp.show_3d_gears {
                        let (pa0, qa0) = body_pose(cx, ia);
                        let (pb0, qb0) = body_pose(cx, ib);
                        let (ca, cb) = match shafts {
                            Some([sa, sb]) => (sa, sb),
                            None => (pa0, pb0),
                        };
                        let w_world = unit3(qrot(qa0, gp.axis));
                        let (u_ab, _v_ab) = ortho_plane_from_centers(w_world, ca, cb);
                        let bore_ratio = gp.bore_ratio.clamp(0.0, 0.85);
                        let color_a = [168, 178, 192];
                        let color_b = [138, 152, 170];
                        let a_has_gear = body_has_gear_asset(cx, p, ia);
                        let b_has_gear = body_has_gear_asset(cx, p, ib);

                        if is_bevel {
                            let wb_raw = unit3(qrot(qb0, gp.axis_b));
                            let w_b = if dot3(wb_raw, wb_raw) > 1e-9 { wb_raw } else { u_ab };
                            let shaft_angle = dot3(w_world, w_b).clamp(-0.999, 0.999).acos().clamp(0.15, std::f64::consts::PI - 0.15);
                            let (ua_bev, va_bev) = ortho_plane_from_centers(w_world, ca, add(ca, w_b));
                            let (ub_bev, vb_bev) = ortho_plane_from_centers(w_b, cb, add(cb, w_world));
                            if !a_has_gear {
                                let spec_a = BevelGearSolidSpec {
                                    z: z1,
                                    z_mate: z2,
                                    module_m: mn,
                                    shaft_angle_rad: shaft_angle,
                                    pressure_angle_rad: alpha_n_deg.to_radians(),
                                    spiral_angle_rad: beta_eff_deg.to_radians(),
                                    face_width_m,
                                    profile_shift: gp.profile_shift_a,
                                    ha_star: gp.ha_star,
                                    hf_star: gp.hf_star,
                                    backlash_m: 0.5 * micro.backlash_m,
                                    tip_relief_m: micro.tip_relief_pinion_m,
                                    lead_crowning_m: micro.lead_crowning_m,
                                    bore_radius_m: bore_ratio * ra,
                                    phase_rad: 0.0,
                                };
                                if let Ok(mesh_a) = build_bevel_gear_mesh(&spec_a) {
                                    emit_body_gear_mesh(
                                        cx,
                                        comp.id,
                                        ia,
                                        format!("{name} (A)"),
                                        mesh_a,
                                        ca,
                                        ua_bev,
                                        va_bev,
                                        w_world,
                                        color_a,
                                    );
                                }
                            }
                            if !b_has_gear {
                                let spec_b = BevelGearSolidSpec {
                                    z: z2,
                                    z_mate: z1,
                                    module_m: mn,
                                    shaft_angle_rad: shaft_angle,
                                    pressure_angle_rad: alpha_n_deg.to_radians(),
                                    spiral_angle_rad: -beta_eff_deg.to_radians(),
                                    face_width_m,
                                    profile_shift: gp.profile_shift_b,
                                    ha_star: gp.ha_star,
                                    hf_star: gp.hf_star,
                                    backlash_m: 0.5 * micro.backlash_m,
                                    tip_relief_m: micro.tip_relief_wheel_m,
                                    lead_crowning_m: micro.lead_crowning_m,
                                    bore_radius_m: bore_ratio * rb,
                                    phase_rad: meshing_phase_b(z1, z2, 0.0, false),
                                };
                                if let Ok(mesh_b) = build_bevel_gear_mesh(&spec_b) {
                                    emit_body_gear_mesh(
                                        cx,
                                        comp.id,
                                        ib,
                                        format!("{name} (B)"),
                                        mesh_b,
                                        cb,
                                        ub_bev,
                                        vb_bev,
                                        w_b,
                                        color_b,
                                    );
                                }
                            }
                        } else if let Some(ref pr) = pair_opt {
                            // Align local +X of mesh frame along mesh direction so tooth #0 of pinion
                            // enters the exact mating tooth space of wheel/ring at t = 0
                            let u_mesh = if epicyclic && !swapped_internal { scale(u_ab, -1.0) } else { u_ab };
                            let v_mesh = cross(w_world, u_mesh);

                            let (spec_a_res, spec_b_res) = if swapped_internal {
                                (GearSolidSpec::from_pair(pr, false), GearSolidSpec::from_pair(pr, true))
                            } else {
                                (GearSolidSpec::from_pair(pr, true), GearSolidSpec::from_pair(pr, false))
                            };
                            if !a_has_gear && let Ok(mut sa) = spec_a_res {
                                if !sa.is_internal {
                                    let r_root = (ra - (sa.hf_star - sa.profile_shift) * mn).max(0.0);
                                    sa.bore_radius_m = bore_ratio * r_root.min(ra);
                                }
                                if let Ok(mesh_a) = build_gear_mesh(&sa) {
                                    emit_body_gear_mesh(
                                        cx,
                                        comp.id,
                                        ia,
                                        format!("{name} (A)"),
                                        mesh_a,
                                        ca,
                                        u_mesh,
                                        v_mesh,
                                        w_world,
                                        color_a,
                                    );
                                }
                            }
                            if !b_has_gear && let Ok(mut sb) = spec_b_res {
                                if !sb.is_internal {
                                    let r_root = (rb - (sb.hf_star - sb.profile_shift) * mn).max(0.0);
                                    sb.bore_radius_m = bore_ratio * r_root.min(rb);
                                }
                                if let Ok(mesh_b) = build_gear_mesh(&sb) {
                                    emit_body_gear_mesh(
                                        cx,
                                        comp.id,
                                        ib,
                                        format!("{name} (B)"),
                                        mesh_b,
                                        cb,
                                        u_mesh,
                                        v_mesh,
                                        w_world,
                                        color_b,
                                    );
                                }
                            }
                        }
                    }

                    // Keep enriched pitch-circle / line-of-action / axis glyph overlay
                    let [first, at] = match shafts {
                        Some([pa, pb]) => [anchor_local(cx, ia, pa), anchor_local(cx, ib, pb)],
                        None => [[0.0; 3]; 2],
                    };
                    cx.visuals.push(Visual::Glyph {
                        at: Anchor { body: ib, local: at },
                        first: Anchor { body: ia, local: first },
                        glyph: Glyph::gear_detailed(
                            gp.axis,
                            [ra, rb],
                            [z1, z2],
                            epicyclic,
                            alpha_n_deg,
                            beta_eff_deg,
                            face_width_m,
                            [gp.profile_shift_a, gp.profile_shift_b],
                            micro.backlash_m,
                            !is_bevel && tf_cyl == ToothForm::Herringbone,
                        ),
                        comp: comp.id,
                        name: name.into(),
                    });
                }
                "pulley" => {
                    use crate::mechviz::glyph::{Glyph, GlyphKind};
                    let pp = params::PulleyParams::try_read(p)?;
                    let [ra, rb] = pair_radii(pp.ra, pp.rb, pp.teeth_a, pp.teeth_b)?;
                    let teeth = [pp.teeth_a.max(0) as u32, pp.teeth_b.max(0) as u32];
                    let id = cx.sim.coupling3d_add(1, ia, ib, [0.0; 3], pp.axis, &[ra, rb])?;
                    cx.reaction_channels(name, id, false);
                    cx.visuals.push(Visual::Glyph {
                        at: Anchor { body: ib, local: [0.0; 3] },
                        first: Anchor { body: ia, local: [0.0; 3] },
                        glyph: Glyph::coupling(GlyphKind::Pulley, pp.axis, [ra, rb], teeth, false),
                        comp: comp.id,
                        name: name.into(),
                    });
                }
                _ => {
                    use crate::gears::mesh3d::{GearSolidSpec, RackSolidSpec, build_gear_mesh, build_rack_mesh};
                    use crate::mechviz::glyph::Glyph;
                    use crate::mechviz::teeth::gear_uses_legacy_sizing;

                    let rp = params::RackPinionParams::try_read(p)?;
                    let legacy = gear_uses_legacy_sizing(comp, "Pitch radius", &["radius"], &["teeth_a"]);
                    let alpha_deg = rp.alpha.clamp(10.0, 35.0);
                    let beta_deg = rp.helix_angle_deg.clamp(-45.0, 45.0);
                    let beta_rad = beta_deg.to_radians();
                    let cos_b = beta_rad.cos().max(1e-3);
                    let (r_pinion, z_pin, mn) = if legacy {
                        let r = rp.radius.max(1e-4);
                        let z_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", rp.teeth_a);
                        let z = if z_in >= 6 { z_in as u32 } else { 20 };
                        let mn = (2.0 * r * cos_b / (z as f64)).max(1e-4);
                        (r, z, mn)
                    } else {
                        let mn = (rp.module_mm * 1e-3).max(1e-4);
                        let z = rp.teeth_a.max(6) as u32;
                        let r = 0.5 * (z as f64) * (mn / cos_b);
                        (r, z, mn)
                    };
                    let face_width_m = if comp.params.contains_key("face_width_mm") && rp.face_width_mm > 0.0 {
                        (rp.face_width_mm * 1e-3).max(0.002)
                    } else if !legacy {
                        (rp.face_width_mm * 1e-3).max(0.002)
                    } else {
                        (10.0 * mn).clamp(0.010, 0.12)
                    };
                    let rack_len = rp.rack_length.max(2.0 * std::f64::consts::PI * mn / cos_b);
                    let d = rp.rack_dir;
                    let id = cx.sim.coupling3d_add(
                        3,
                        ia,
                        ib,
                        rp.pinion_pos,
                        rp.pinion_axis,
                        &[r_pinion, alpha_deg, d[0], d[1], d[2]],
                    )?;
                    cx.reaction_channels(name, id, false);

                    // Construct orthonormal rack-pinion mesh frame matching ChLinkMateRackPinion
                    let zp = unit3(rp.pinion_axis);
                    let xr_raw = sub(d, scale(zp, dot3(d, zp)));
                    let xr = if norm(xr_raw) > 1e-9 {
                        scale(xr_raw, 1.0 / norm(xr_raw))
                    } else {
                        ortho_plane_from_centers(zp, [0.0; 3], [1.0, 0.0, 0.0]).0
                    };
                    let yr = cross(zp, xr);
                    let (pb0, _qb0) = body_pose(cx, ib);
                    let off = sub(pb0, rp.pinion_pos);
                    let sgn = if dot3(off, yr) >= 0.0 { 1.0 } else { -1.0 };
                    let n_rack = scale(yr, sgn);
                    let contact_world = add(rp.pinion_pos, scale(n_rack, r_pinion));
                    let v_rack = scale(n_rack, -1.0); // rack teeth point toward pinion (-n_rack)
                    let u_rack = cross(v_rack, zp); // right-handed (u_rack, v_rack, zp); matches cross(zp, n_rack)
                    let s_along = dot3(sub(pb0, contact_world), u_rack);
                    let rack_origin_world = add(contact_world, scale(u_rack, s_along));

                    let mt = mn / cos_b;
                    let pt = std::f64::consts::PI * mt;
                    let n_rack_teeth = ((rack_len / pt).round() as u32).clamp(4, 240);
                    let rack_len_exact = (n_rack_teeth as f64) * pt;
                    let u_contact = dot3(sub(contact_world, rack_origin_world), u_rack);
                    let delta_u = (u_contact + 0.5 * rack_len_exact).rem_euclid(pt);
                    let pinion_phase = -delta_u / r_pinion.max(1e-9);
                    let micro = build_micro_geometry(
                        crate::gears::nvh::gear_microgeometry_enabled(comp),
                        rp.tip_relief_um,
                        rp.tip_relief_b_um,
                        rp.tip_relief_len_frac,
                        rp.tip_relief_exp,
                        rp.root_relief_um,
                        rp.root_relief_b_um,
                        rp.profile_crowning_um,
                        rp.lead_crowning_um,
                        rp.end_relief_um,
                        rp.helix_slope_um,
                        rp.misalignment_mrad,
                        rp.backlash_mm,
                        rp.tip_chamfer_mm,
                        rp.edge_chamfer_mm,
                    );

                    if rp.show_3d_gears {
                        let a_has_gear = body_has_gear_asset(cx, p, ia);
                        let b_has_gear = body_has_gear_asset(cx, p, ib);
                        if !a_has_gear {
                            let r_root = (r_pinion - (rp.hf_star - rp.profile_shift_a) * mn).max(0.0);
                            let pin_spec = GearSolidSpec {
                                z: z_pin,
                                module_n_m: mn,
                                pressure_angle_n_rad: alpha_deg.to_radians(),
                                helix_angle_rad: beta_rad,
                                herringbone: false,
                                is_internal: false,
                                face_width_m,
                                profile_shift: rp.profile_shift_a,
                                ha_star: rp.ha_star,
                                hf_star: rp.hf_star,
                                rho_fp_star: rp.rho_fp_star,
                                backlash_m: 0.5 * micro.backlash_m,
                                tip_relief_m: micro.tip_relief_pinion_m,
                                tip_relief_length_frac: micro.tip_relief_length_frac,
                                tip_relief_exponent: micro.tip_relief_exponent,
                                root_relief_m: micro.root_relief_pinion_m,
                                profile_crowning_m: micro.profile_crowning_m,
                                lead_crowning_m: micro.lead_crowning_m,
                                end_relief_m: micro.end_relief_m,
                                helix_slope_mod_m: micro.helix_slope_mod_m,
                                tip_chamfer_m: micro.tip_chamfer_m,
                                edge_chamfer_m: micro.edge_chamfer_m,
                                bore_radius_m: 0.25 * r_root.min(r_pinion),
                                phase_rad: pinion_phase,
                                ..Default::default()
                            };
                            if let Ok(mesh_pin) = build_gear_mesh(&pin_spec) {
                                emit_body_gear_mesh(
                                    cx,
                                    comp.id,
                                    ia,
                                    format!("{name} (pinion)"),
                                    mesh_pin,
                                    rp.pinion_pos,
                                    n_rack,
                                    u_rack,
                                    zp,
                                    [168, 178, 192],
                                );
                            }
                        }
                        if !b_has_gear {
                            let rack_spec = RackSolidSpec {
                                module_n_m: mn,
                                pressure_angle_n_rad: alpha_deg.to_radians(),
                                helix_angle_rad: beta_rad,
                                n_teeth: n_rack_teeth,
                                face_width_m,
                                backing_height_m: (2.2 * mn).max(0.005),
                                ha_star: rp.ha_star,
                                hf_star: rp.hf_star,
                                backlash_m: 0.5 * micro.backlash_m,
                                tip_relief_m: micro.tip_relief_wheel_m,
                                lead_crowning_m: micro.lead_crowning_m,
                                edge_chamfer_m: micro.edge_chamfer_m,
                            };
                            if let Ok(mesh_rack) = build_rack_mesh(&rack_spec) {
                                emit_body_gear_mesh(
                                    cx,
                                    comp.id,
                                    ib,
                                    format!("{name} (rack)"),
                                    mesh_rack,
                                    rack_origin_world,
                                    u_rack,
                                    v_rack,
                                    zp,
                                    [138, 152, 170],
                                );
                            }
                        }
                    }

                    // Emit pitch-circle / pitch-line / line-of-action glyph overlay
                    let (_, qa0) = body_pose(cx, ia);
                    let axis_local_a = qrot([qa0[0], -qa0[1], -qa0[2], -qa0[3]], zp);
                    let loc_b = anchor_local(cx, ib, contact_world);
                    let loc_a = anchor_local(cx, ia, rp.pinion_pos);
                    cx.visuals.push(Visual::Glyph {
                        at: Anchor { body: ib, local: loc_b },
                        first: Anchor { body: ia, local: loc_a },
                        glyph: Glyph::rack_pinion(
                            axis_local_a,
                            r_pinion,
                            rack_len_exact,
                            z_pin,
                            alpha_deg,
                            beta_deg,
                            face_width_m,
                            rp.profile_shift_a,
                            micro.backlash_m,
                        )
                        .with_rack_dir(u_rack),
                        comp: comp.id,
                        name: name.into(),
                    });
                }
            }
        }
        "motor_rot" | "motor_lin" => {
            let rot = def.kind == "motor_rot";
            let mp = params::MotorDriveParams::try_read(p)?;
            let mode = match mp.mode.as_str() {
                "Angle" | "Position" => 0,
                "Speed" => 1,
                _ => 2,
            };
            let (lbl, unit, dmin, dmax, is_pos) = match (rot, mode) {
                (true, 0) => ("Angle", "rad", -std::f64::consts::PI, std::f64::consts::PI, true),
                (true, 1) => ("Speed", "rad/s", -10.0, 10.0, false),
                (true, _) => ("Torque", "N·m", -50.0, 50.0, false),
                (false, 0) => ("Position", "m", -1.0, 1.0, true),
                (false, 1) => ("Speed", "m/s", -2.0, 2.0, false),
                (false, _) => ("Force", "N", -100.0, 100.0, false),
            };
            let fid =
                cx.func_live(p.project, comp.id, name, def.kind, "fn", lbl, unit, dmin, dmax, is_pos, &mp.fn_spec)?;
            let (pa, pb) = if rot { ("rotor", "stator") } else { ("slider", "guide") };
            let (a, b) = (frame(cx, pa)?, frame(cx, pb)?);
            let (pos, axis) = resolve_location(cx, p, pa, pb, a, b, [0.0, 0.0, 1.0])?;
            let guide = match mp.guide.as_str() {
                "Cylindrical" => 1,
                "Free" => {
                    if rot {
                        2
                    } else {
                        1
                    }
                }
                _ => 0,
            };
            let id = if rot {
                cx.sim.motor_rot_add(mode, a, b, pos, axis, fid, guide)
            } else {
                cx.sim.motor_lin_add(mode, a, b, pos, axis, fid, guide)
            }?;
            if rot {
                cx.ch(name, "angle", "rad", Probe::Item(id, 0));
                cx.ch(name, "speed", "rad/s", Probe::Item(id, 1));
                cx.ch(name, "torque", "N·m", Probe::Item(id, 2));
                cx.ch(name, "angular acceleration", "rad/s²", Probe::Item(id, 4));
            } else {
                cx.ch(name, "position", "m", Probe::Item(id, 0));
                cx.ch(name, "speed", "m/s", Probe::Item(id, 1));
                cx.ch(name, "force", "N", Probe::Item(id, 2));
                cx.ch(name, "acceleration", "m/s²", Probe::Item(id, 4));
            }
            cx.ch(name, "power", "W", Probe::Item(id, 3));
            cx.resolved.push((comp.id, "motor location".into(), pos));
            if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
                let first = cx.anchor(a, pos);
                cx.visuals.push(match (crate::mechviz::glyph::GlyphKind::of(def.kind), first) {
                    (Some(gk), Some(first)) => Visual::Glyph {
                        at: an,
                        first,
                        glyph: crate::mechviz::glyph::Glyph::joint(gk, axis),
                        comp: comp.id,
                        name: name.into(),
                    },
                    _ => Visual::Joint { at: an, axis, comp: comp.id, name: name.into() },
                });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
        }
        "hydraulic_actuator" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let hp = params::HydraulicActuatorParams::try_read(p)?;
            let fid = cx.func_live(
                p.project,
                comp.id,
                name,
                def.kind,
                "input",
                "Valve command",
                "-",
                -1.0,
                1.0,
                false,
                &hp.input,
            )?;
            let prm = [hp.p_pump, hp.p_tank, hp.l1, hp.l2, hp.p1, hp.p2, hp.f0, hp.piston_d, hp.rod_d];
            if prm[7] <= 0.0 || prm[8] < 0.0 || prm[8] >= prm[7] {
                return Err(format!(
                    "{name}: the rod diameter must be smaller than the piston diameter (both positive)"
                ));
            }
            let id = cx.sim.hydraulic_add(ia, ib, pa, pb, fid, prm)?;
            cx.ch(name, "actuator force", "N", Probe::Item(id, 0));
            cx.ch(name, "chamber pressure 1", "Pa", Probe::Item(id, 1));
            cx.ch(name, "chamber pressure 2", "Pa", Probe::Item(id, 2));
            cx.ch(name, "valve spool position", "-", Probe::Item(id, 3));
            cx.ch(name, "valve command", "-", Probe::Item(id, 4));
            let x = Anchor { body: ia, local: anchor_local(cx, ia, pa) };
            let y = Anchor { body: ib, local: anchor_local(cx, ib, pb) };
            cx.visuals.push(Visual::Link {
                a: x,
                b: y,
                style: LinkStyle::Actuator,
                comp: comp.id,
                l0: prm[2] + prm[3],
                r: 0.0,
            });
        }
        "shaft_body" | "shaft_body_trans" => {
            let s = shaft("shaft").ok_or("shaft interface is not connected")?;
            let b = body(cx, "body")?;
            let (ty, axis, pos) = if def.kind == "shaft_body" {
                let sb = params::ShaftBodyParams::try_read(p)?;
                (0, sb.axis, [0.0; 3])
            } else {
                let sb = params::ShaftBodyTransParams::try_read(p)?;
                (1, sb.axis, sb.pos)
            };
            let id = cx.sim.shaft_body_add(ty, s, b, axis, pos)?;
            cx.ch(
                name,
                if ty == 0 { "reaction torque on shaft" } else { "reaction force on shaft" },
                if ty == 0 { "N·m" } else { "N" },
                Probe::Item(id, 0),
            );
        }
        "gearbox" => {
            let gs = cx.ground_shaft()?;
            let (a, b) = (shaft("in").unwrap_or(gs), shaft("out").unwrap_or(gs));
            let h = body(cx, "housing")?;
            let gp = params::GearboxParams::try_read(p)?;
            let ty = if gp.gearbox_type.starts_with("Angled") { 1 } else { 0 };
            let (d1, d2) = if ty == 0 { (gp.dir, [0.0, 1.0, 0.0]) } else { (gp.dir1, gp.dir2) };
            let ratio = if crate::mechviz::teeth::gear_uses_legacy_sizing(
                comp,
                "Ratio",
                &["ratio"],
                &["teeth_in", "teeth_out"],
            ) {
                let z_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
                let z_out = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
                crate::mechviz::teeth::speed_ratio(gp.ratio, z_in, z_out).map_err(|e| format!("{name}: {e}"))?
            } else {
                if gp.teeth_in <= 0 || gp.teeth_out <= 0 {
                    return Err(format!("{name}: teeth_in and teeth_out must be positive"));
                }
                (if gp.internal { 1.0 } else { -1.0 }) * (gp.teeth_in as f64) / (gp.teeth_out as f64)
            };
            let id = cx.sim.shaft_gearbox_add(ty, a, b, h, ratio, d1, d2)?;
            cx.gear_backlash_handles
                .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
            let eta = gp.eta.clamp(0.01, 1.0);
            let hw = mech_heat_wired(p.project, comp.id);
            if eta < 1.0 || hw {
                let drag_item = if eta < 1.0 {
                    Some(cx.sim.shaft_couple_add(12, a, gs, -1, &[], -1, -1)?)
                } else {
                    None
                };
                cx.mech_heat.push(MechHeatEntry::new(
                    comp.id,
                    MechHeatKind::Gear { item_id: id, s_in: a, eta, drag_item },
                ));
            }
            cx.ch(name, "torque on input", "N·m", Probe::Item(id, 0));
            cx.ch(name, "torque on output", "N·m", Probe::Item(id, 1));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("reaction torque on housing {l}"), "N·m", Probe::Item(id, 2 + k));
            }
            let has_3d_parts = !cx.vehicles.is_empty() || has_explicit_3d_parts(&cx.visuals);
            if should_emit_0d_gear_preview(&gp.show_3d_preview, has_3d_parts)
                && (gp.show_3d_preview == "Always" || !body_has_gear_asset(cx, p, h))
            {
                let (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro) =
                    resolve_gearbox_preview_spec(comp, &gp, ratio, ty == 1);
                if ty == 0 {
                    let w = unit3(d1);
                    let (u, v) = ortho_plane_from_centers(w, [0.0; 3], [1.0, 0.0, 0.0]);
                    let origin_loc = if h >= 0 { [0.0; 3] } else { [0.0, 0.0, cx.gear_preview_cursor_z] };
                    let spin_scale_b = if is_internal {
                        if ratio >= 0.0 { 1.0 } else { -1.0 }
                    } else if ratio <= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    emit_cylindrical_driven_pair(
                        cx,
                        comp.id,
                        name,
                        h,
                        origin_loc,
                        u,
                        v,
                        w,
                        a,
                        b,
                        1.0,
                        spin_scale_b,
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        helix_deg,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        gp.rho_fp_star,
                        is_internal,
                        tf_cyl,
                        micro,
                    );
                    if h < 0 {
                        cx.gear_preview_cursor_z += fw * 1.8 + 0.02;
                    }
                } else {
                    let apex_loc = if h >= 0 { [0.0; 3] } else { [0.0, 0.0, cx.gear_preview_cursor_z] };
                    let spin_scale_b = if ratio <= 0.0 { 1.0 } else { -1.0 };
                    emit_bevel_driven_pair(
                        cx,
                        comp.id,
                        name,
                        h,
                        apex_loc,
                        d1,
                        d2,
                        a,
                        b,
                        1.0,
                        spin_scale_b,
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        helix_deg,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        micro,
                    );
                    if h < 0 {
                        cx.gear_preview_cursor_z += (z1.max(z2) as f64) * mn + 0.03;
                    }
                }
            }
        }
        k @ ("torsion_spring" | "gear" | "clutch" | "brake" | "motor_speed" | "motor_angle" | "torque_source"
        | "engine" | "planetary" | "torque_converter" | "elastic_gear" | "freewheel" | "applied_torque") => {
            let gs = cx.ground_shaft()?;
            let sh = |interface: &str| shaft(interface).unwrap_or(gs);
            match k {
                "torsion_spring" => {
                    let ts = params::TorsionSpringParams::try_read(p)?;
                    let id = cx.sim.shaft_couple_add(0, sh("A"), sh("B"), -1, &[ts.k, ts.c, ts.phase], -1, -1)?;
                    cx.ch(name, "torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "twist angle", "rad", Probe::Item(id, 1));
                    cx.ch(name, "twist rate", "rad/s", Probe::Item(id, 2));
                    cx.ch(name, "elastic energy", "J", Probe::Item(id, 3));
                }
                "elastic_gear" => {
                    use crate::gears::involute::{GearMaterial, ToothForm, solve_mesh_cycle};
                    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

                    let eg = params::ElasticGearParams::try_read(p)?;
                    let legacy = gear_uses_legacy_sizing(comp, "Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"]);
                    let tf_cyl = gear_effective_tooth_form(comp, eg.helix_angle_deg);
                    let helix_deg = if tf_cyl == ToothForm::Spur {
                        0.0
                    } else {
                        eg.helix_angle_deg.clamp(-45.0, 45.0)
                    };
                    let alpha_deg = eg.pressure_angle_deg.clamp(10.0, 35.0);
                    let eg_tip_relief_b_um = if comp.params.contains_key("tip_relief_b_um") {
                        eg.tip_relief_b_um
                    } else {
                        eg.tip_relief_um
                    };
                    let micro = build_micro_geometry(
                        crate::gears::nvh::gear_microgeometry_enabled(comp),
                        eg.tip_relief_um,
                        eg_tip_relief_b_um,
                        eg.tip_relief_len_frac,
                        eg.tip_relief_exp,
                        eg.root_relief_um,
                        eg.root_relief_b_um,
                        eg.profile_crowning_um,
                        eg.lead_crowning_um,
                        eg.end_relief_um,
                        eg.helix_slope_um,
                        eg.misalignment_mrad,
                        eg.backlash_mm,
                        eg.tip_chamfer_mm,
                        eg.edge_chamfer_mm,
                    );
                    let mat = GearMaterial {
                        e_pa: (eg.young_gpa.max(1.0)) * 1e9,
                        nu: eg.poisson.clamp(0.05, 0.49),
                        ..GearMaterial::case_hardened_steel()
                    };

                    let (ra, rb, z1, z2, mn, width, pair_opt) = if legacy {
                        let za_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", eg.teeth_a);
                        let zb_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_b", eg.teeth_b);
                        let [ra, rb] = crate::mechviz::teeth::pair_radii(eg.ra, eg.rb, za_in, zb_in)
                            .map_err(|e| format!("{name}: {e}"))?;
                        let [z1, z2] = crate::mechviz::teeth::draw_counts(ra, rb, za_in, zb_in);
                        let mn = if comp.params.contains_key("module_mm") && eg.module_mm > 0.0 {
                            (eg.module_mm * 1e-3).clamp(0.0003, 0.1)
                        } else {
                            (2.0 * ra * helix_deg.to_radians().cos() / (z1 as f64)).clamp(0.0003, 0.1)
                        };
                        let w = if comp.params.contains_key("face_width_mm") && eg.face_width_mm > 0.0 {
                            (eg.face_width_mm * 1e-3).max(0.002)
                        } else {
                            (10.0 * mn).clamp(0.010, 0.12)
                        };
                        let (pair, _) = build_cylindrical_pair(
                            z1,
                            z2,
                            mn,
                            alpha_deg,
                            helix_deg,
                            w,
                            eg.profile_shift_a,
                            eg.profile_shift_b,
                            eg.ha_star,
                            eg.hf_star,
                            eg.rho_fp_star,
                            eg.internal,
                            tf_cyl,
                            mat,
                            micro,
                        );
                        (ra, rb, z1, z2, mn, w, pair)
                    } else {
                        let z1 = eg.teeth_a.max(6) as u32;
                        let z2 = eg.teeth_b.max(6) as u32;
                        let mn = (eg.module_mm * 1e-3).max(1e-4);
                        let w = (eg.face_width_mm * 1e-3).max(0.001);
                        let (pair, swapped) = build_cylindrical_pair(
                            z1,
                            z2,
                            mn,
                            alpha_deg,
                            helix_deg,
                            w,
                            eg.profile_shift_a,
                            eg.profile_shift_b,
                            eg.ha_star,
                            eg.hf_star,
                            eg.rho_fp_star,
                            eg.internal,
                            tf_cyl,
                            mat,
                            micro,
                        );
                        let mt = mn / helix_deg.to_radians().cos().max(1e-3);
                        let (ra, rb) = if let Some(ref pr) = pair
                            && let Ok(g) = pr.geometry()
                        {
                            if swapped { (g.rw2_m, g.rw1_m) } else { (g.rw1_m, g.rw2_m) }
                        } else {
                            (0.5 * (z1 as f64) * mt, 0.5 * (z2 as f64) * mt)
                        };
                        (ra, rb, z1, z2, mn, w, pair)
                    };

                    let need_mesh = eg.stiffness_mode == "From geometry & material" || eg.time_varying_mesh;
                    let mesh_opt = if need_mesh {
                        pair_opt
                            .as_ref()
                            .and_then(|pr| solve_mesh_cycle(pr, eg.ref_torque_nm.abs().max(1.0), 64, 21).ok())
                    } else {
                        None
                    };
                    let k_eff = if eg.stiffness_mode == "From geometry & material" {
                        mesh_opt
                            .as_ref()
                            .map(|m| m.mean_stiffness_n_per_m)
                            .filter(|&v| v > 0.0 && v.is_finite())
                            .unwrap_or(eg.k)
                    } else {
                        eg.k
                    };
                    let backlash_m = eg.backlash_mm.max(0.0) * 1e-3;
                    let mut pvec = vec![ra, rb, eg.internal as i32 as f64, k_eff, eg.c];
                    let mut tvms_active = false;
                    if eg.time_varying_mesh
                        && ra > 0.0
                        && k_eff > 0.0
                        && let Some(ref mesh) = mesh_opt
                        && let Some((ak, bk, ae, be)) = compute_tvms_harmonics(mesh, ra, k_eff)
                    {
                        pvec.push(z1 as f64);
                        pvec.push(k_eff);
                        for h in 0..3 {
                            pvec.push(ak[h]);
                            pvec.push(bk[h]);
                        }
                        for h in 0..3 {
                            pvec.push(ae[h]);
                            pvec.push(be[h]);
                        }
                        pvec.push(backlash_m); // np == 20
                        tvms_active = true;
                        cx.log.push(format!(
                            "{name}: time-varying mesh enabled (z1={z1}, β={helix_deg:.1}°, b={:.1} mm, k_mean={k_eff:.2e} N/m, PPTE={:.2} µm)",
                            width * 1e3,
                            mesh.ppte_m * 1e6
                        ));
                    } else if backlash_m > 0.0 {
                        pvec.push(backlash_m); // np == 6
                    }

                    let (s_a, s_b) = (sh("A"), sh("B"));
                    let id = cx.sim.shaft_couple_add(9, s_a, s_b, -1, &pvec, -1, -1)?;
                    cx.gear_backlash_handles
                        .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
                    cx.ch(name, "contact force", "N", Probe::Item(id, 0));
                    cx.ch(name, "torque on A", "N·m", Probe::Item(id, 1));
                    cx.ch(name, "torque on B", "N·m", Probe::Item(id, 2));
                    if tvms_active {
                        cx.ch(name, "mesh stiffness", "N/m", Probe::Item(id, 3));
                    }
                    let has_3d_parts = !cx.vehicles.is_empty() || has_explicit_3d_parts(&cx.visuals);
                    if should_emit_0d_gear_preview(&eg.show_3d_preview, has_3d_parts) {
                        let z_pos = cx.gear_preview_cursor_z;
                        emit_cylindrical_driven_pair(
                            cx,
                            comp.id,
                            name,
                            -1,
                            [0.0, 0.0, z_pos],
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                            s_a,
                            s_b,
                            1.0,
                            1.0,
                            z1,
                            z2,
                            mn,
                            alpha_deg,
                            helix_deg,
                            width,
                            eg.profile_shift_a,
                            eg.profile_shift_b,
                            eg.ha_star,
                            eg.hf_star,
                            eg.rho_fp_star,
                            eg.internal,
                            tf_cyl,
                            micro,
                        );
                        cx.gear_preview_cursor_z += width * 1.8 + 0.02;
                    }
                }
                "freewheel" => {
                    let fw = params::FreewheelParams::try_read(p)?;
                    let id = cx.sim.shaft_couple_add(
                        10,
                        sh("A"),
                        sh("B"),
                        -1,
                        &[if fw.mode == "Ratcheting" { 1.0 } else { 0.0 }, fw.teeth as f64, fw.reverse as i32 as f64],
                        -1,
                        -1,
                    )?;
                    cx.ch(name, "transmitted torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "relative speed", "rad/s", Probe::Item(id, 1));
                }
                "applied_torque" => {
                    let at = params::AppliedTorqueParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        k,
                        "torque",
                        "Applied torque",
                        "N·m",
                        -50.0,
                        50.0,
                        false,
                        &at.torque,
                    )?;
                    let id = cx.sim.shaft_couple_add(11, sh("shaft"), gs, -1, &[], f, -1)?;
                    cx.ch(name, "applied torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "shaft speed", "rad/s", Probe::Shaft(sh("shaft"), 1));
                    cx.ch(
                        name,
                        "power",
                        "W",
                        Probe::Prod(Arc::new(Probe::Item(id, 0)), Arc::new(Probe::Shaft(sh("shaft"), 1))),
                    );
                }
                "gear" => {
                    let gp = params::GearParams::try_read(p)?;
                    let ratio = if crate::mechviz::teeth::gear_uses_legacy_sizing(
                        comp,
                        "Ratio",
                        &["ratio"],
                        &["teeth_in", "teeth_out"],
                    ) {
                        let z_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
                        let z_out = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
                        crate::mechviz::teeth::speed_ratio(gp.ratio, z_in, z_out)
                            .map_err(|e| format!("{name}: {e}"))?
                    } else {
                        if gp.teeth_in <= 0 || gp.teeth_out <= 0 {
                            return Err(format!("{name}: teeth_in and teeth_out must be positive"));
                        }
                        (if gp.internal { 1.0 } else { -1.0 }) * (gp.teeth_in as f64) / (gp.teeth_out as f64)
                    };
                    let s_in = sh("in");
                    let s_out = sh("out");
                    let id = cx.sim.shaft_couple_add(1, s_in, s_out, -1, &[ratio], -1, -1)?;
                    cx.gear_backlash_handles
                        .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
                    let eta = gp.eta.clamp(0.01, 1.0);
                    let hw = mech_heat_wired(p.project, comp.id);
                    if eta < 1.0 || hw {
                        let drag_item = if eta < 1.0 {
                            Some(cx.sim.shaft_couple_add(12, s_in, gs, -1, &[], -1, -1)?)
                        } else {
                            None
                        };
                        cx.mech_heat.push(MechHeatEntry::new(
                            comp.id,
                            MechHeatKind::Gear { item_id: id, s_in, eta, drag_item },
                        ));
                    }
                    cx.ch(name, "torque on input", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "torque on output", "N·m", Probe::Item(id, 1));
                    let has_3d_parts = !cx.vehicles.is_empty() || has_explicit_3d_parts(&cx.visuals);
                    if should_emit_0d_gear_preview(&gp.show_3d_preview, has_3d_parts) {
                        let (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro) =
                            resolve_gear_preview_spec(comp, &gp, ratio);
                        let z_pos = cx.gear_preview_cursor_z;
                        let spin_scale_out = if is_internal {
                            if ratio >= 0.0 { 1.0 } else { -1.0 }
                        } else if ratio <= 0.0 {
                            1.0
                        } else {
                            -1.0
                        };
                        emit_cylindrical_driven_pair(
                            cx,
                            comp.id,
                            name,
                            -1,
                            [0.0, 0.0, z_pos],
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                            s_in,
                            s_out,
                            1.0,
                            spin_scale_out,
                            z1,
                            z2,
                            mn,
                            alpha_deg,
                            helix_deg,
                            fw,
                            gp.profile_shift_a,
                            gp.profile_shift_b,
                            gp.ha_star,
                            gp.hf_star,
                            gp.rho_fp_star,
                            is_internal,
                            tf_cyl,
                            micro,
                        );
                        cx.gear_preview_cursor_z += fw * 1.8 + 0.02;
                    }
                }
                "clutch" | "brake" => {
                    let cb = params::ClutchBrakeParams::try_read(p)?;
                    let lbl = if k == "clutch" { "Clutch" } else { "Brake" };
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        k,
                        "modulation",
                        lbl,
                        "-",
                        0.0,
                        1.0,
                        false,
                        &cb.modulation,
                    )?;
                    let hw = mech_heat_wired(p.project, comp.id);
                    let (f_use, fn_live_id) = if cb.fade_tc != 0.0 {
                        if cx.interactive {
                            (f, Some(f))
                        } else {
                            let live = cx.sim.function_wrap_live(f)?;
                            (live, Some(live))
                        }
                    } else {
                        (f, None)
                    };
                    let (a, b) = if k == "clutch" { (sh("A"), sh("B")) } else { (sh("shaft"), gs) };
                    let id = cx.sim.shaft_couple_add(2, a, b, -1, &[cb.tmax], f_use, -1)?;
                    if hw || cb.fade_tc != 0.0 {
                        cx.mech_heat.push(MechHeatEntry::new(
                            comp.id,
                            MechHeatKind::ClutchBrake {
                                item_id: id,
                                fn_live_id,
                                base_mod: cb.modulation,
                                fade_tc: cb.fade_tc,
                                fade_t_ref: cb.fade_t_ref,
                                fade_min: cb.fade_min.clamp(0.0, 1.0),
                            },
                        ));
                    }
                    cx.ch(name, "transmitted torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "slip speed", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "engagement", "-", Probe::Item(id, 2));
                    cx.ch(name, "dissipated power", "W", Probe::Item(id, 3));
                }
                "motor_speed" | "motor_angle" | "torque_source" => {
                    let (ty, key, lbl, unit, dmin, dmax, is_pos, spec) = match k {
                        "motor_speed" => (
                            3,
                            "speed",
                            "Speed",
                            "rad/s",
                            -50.0,
                            50.0,
                            false,
                            params::MotorSpeedParams::try_read(p)?.speed,
                        ),
                        "motor_angle" => (
                            4,
                            "angle",
                            "Angle",
                            "rad",
                            -std::f64::consts::PI,
                            std::f64::consts::PI,
                            true,
                            params::MotorAngleParams::try_read(p)?.angle,
                        ),
                        _ => (
                            5,
                            "torque",
                            "Torque",
                            "N·m",
                            -50.0,
                            50.0,
                            false,
                            params::TorqueSourceParams::try_read(p)?.torque,
                        ),
                    };
                    let f = cx.func_live(p.project, comp.id, name, k, key, lbl, unit, dmin, dmax, is_pos, &spec)?;
                    let id = cx.sim.shaft_couple_add(ty, sh("out"), sh("stator"), -1, &[], f, -1)?;
                    cx.ch(name, "motor torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "relative angle", "rad", Probe::Item(id, 1));
                    cx.ch(name, "relative speed", "rad/s", Probe::Item(id, 2));
                    cx.ch(name, "power", "W", Probe::Item(id, 3));
                }
                "engine" => {
                    let ep = params::EngineParams::try_read(p)?;
                    let f1 = cx.func(&ep.curve)?;
                    let f2 = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        k,
                        "throttle",
                        "Throttle",
                        "-",
                        0.0,
                        1.0,
                        false,
                        &ep.throttle,
                    )?;
                    let id = cx.sim.shaft_couple_add(6, sh("crank"), sh("block"), -1, &[], f1, f2)?;
                    cx.ch(name, "engine torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "engine speed", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "throttle", "-", Probe::Item(id, 2));
                    cx.ch(name, "power", "W", Probe::Item(id, 3));
                }
                "planetary" => {
                    let pp = params::PlanetaryParams::try_read(p)?;
                    let t0 = if crate::mechviz::teeth::gear_uses_legacy_sizing(
                        comp,
                        "Ordinary ratio t0",
                        &["t0"],
                        &["teeth_sun", "teeth_ring"],
                    ) {
                        let z_s = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_sun", pp.teeth_sun);
                        let z_r = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_ring", pp.teeth_ring);
                        crate::mechviz::teeth::willis_t0(pp.t0, z_s, z_r).map_err(|e| format!("{name}: {e}"))?
                    } else {
                        if pp.teeth_sun <= 0 || pp.teeth_ring <= 0 {
                            return Err(format!("{name}: teeth_sun and teeth_ring must be positive"));
                        }
                        -(pp.teeth_ring as f64) / (pp.teeth_sun as f64)
                    };
                    let (s_c, s_r, s_s) = (sh("carrier"), sh("ring"), sh("sun"));
                    let id = cx.sim.shaft_couple_add(7, s_c, s_r, s_s, &[t0], -1, -1)?;
                    cx.gear_backlash_handles
                        .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
                    let eta = pp.eta.clamp(0.01, 1.0);
                    let hw = mech_heat_wired(p.project, comp.id);
                    if eta < 1.0 || hw {
                        let drag_item = if eta < 1.0 {
                            Some(cx.sim.shaft_couple_add(12, s_s, s_c, -1, &[], -1, -1)?)
                        } else {
                            None
                        };
                        cx.mech_heat.push(MechHeatEntry::new(
                            comp.id,
                            MechHeatKind::Planetary { item_id: id, s_carrier: s_c, s_sun: s_s, eta, drag_item },
                        ));
                    }
                    cx.ch(name, "torque on carrier", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "torque on ring", "N·m", Probe::Item(id, 1));
                    cx.ch(name, "torque on sun", "N·m", Probe::Item(id, 2));
                    let has_3d_parts = !cx.vehicles.is_empty() || has_explicit_3d_parts(&cx.visuals);
                    if should_emit_0d_gear_preview(&pp.show_3d_preview, has_3d_parts) {
                        let (z_s, z_p, z_r, n_planets, mn, fw, tf_cyl, alpha_deg, helix_deg, micro) =
                            resolve_planetary_preview_spec(comp, &pp, t0);
                        let z_pos = cx.gear_preview_cursor_z;
                        emit_planetary_driven_set(
                            cx,
                            comp.id,
                            name,
                            [0.0, 0.0, z_pos],
                            s_c,
                            s_r,
                            s_s,
                            z_s,
                            z_p,
                            z_r,
                            n_planets,
                            mn,
                            alpha_deg,
                            helix_deg,
                            fw,
                            pp.profile_shift_a,
                            pp.profile_shift_b,
                            pp.profile_shift_ring,
                            pp.ha_star,
                            pp.hf_star,
                            pp.rho_fp_star,
                            tf_cyl,
                            micro,
                        );
                        cx.gear_preview_cursor_z += fw * 1.8 + 0.02;
                    }
                }
                _ => {
                    let tc = params::TorqueConverterParams::try_read(p)?;
                    let f1 = cx.func(&tc.capacity)?;
                    let f2 = cx.func(&tc.torque_ratio)?;
                    let (s_i, s_t, s_st) = (sh("impeller"), sh("turbine"), sh("stator"));
                    let id = cx.sim.shaft_couple_add(8, s_i, s_t, s_st, &[], f1, f2)?;
                    let visc_drag = tc.visc_drag.max(0.0);
                    let hw = mech_heat_wired(p.project, comp.id);
                    if hw || visc_drag > 0.0 {
                        let drag_item = if visc_drag > 0.0 {
                            Some(cx.sim.shaft_couple_add(12, s_i, s_t, -1, &[], -1, -1)?)
                        } else {
                            None
                        };
                        cx.mech_heat.push(MechHeatEntry::new(
                            comp.id,
                            MechHeatKind::TorqueConverter {
                                item_id: id,
                                s_imp: s_i,
                                s_turb: s_t,
                                s_stator: s_st,
                                visc_drag,
                                visc_beta: tc.visc_beta,
                                visc_t_ref: tc.visc_t_ref.max(1.0),
                                drag_item,
                            },
                        ));
                    }
                    cx.ch(name, "impeller torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "turbine torque", "N·m", Probe::Item(id, 1));
                    cx.ch(name, "speed ratio", "-", Probe::Item(id, 2));
                }
            }
        }
        // ---------------------------------------------------------------- boundary conditions
        "fixed_support" | "prescribed_motion" | "force" | "pressure" | "fe_body_load" | "fe_elastic_support"
        | "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source"
        | "heat_source_moving" | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
            if crate::validate::analysis_map::is_wired_to_am_analysis(p.project, comp.id) {
                return Ok(());
            }
            let interface = &def.interfaces[0].name;
            // supports of peridynamic regions are applied when the matter is created
            let on_peri = p.project.connections.iter().any(|c| {
                let o = if c.a.comp == comp.id {
                    Some((c.b.comp, &c.b.interface))
                } else if c.b.comp == comp.id {
                    Some((c.a.comp, &c.a.interface))
                } else {
                    None
                };
                o.map(|(id, pt)| pt == "region" && p.project.comp(id).map(|x| x.kind == "peri_solid").unwrap_or(false))
                    .unwrap_or(false)
            });
            if on_peri {
                if def.kind != "fixed_support" {
                    return Err("only a Fixed Support can be wired to a peridynamic region".into());
                }
                return Ok(());
            }
            let Some(r) = rf(interface) else {
                return Err(
                    "is not connected to anything: wire its interface to the body, node or connection area it acts on"
                        .into(),
                );
            };
            boundary_condition(cx, comp, def.kind, p, &r)?;
        }
        "point_probe" => {
            let Some(r) = rf("at") else {
                return Err(
                    "is not connected to anything: wire its 'at' interface to the body or connection area it measures"
                        .into(),
                );
            };
            match r {
                Ref::Frame(FrameRef::Body(b)) => {
                    let lp = params::PointProbeParams::try_read(p)?.point;
                    let s = cx.sim.body_get(b);
                    let w0 = add([s[0], s[1], s[2]], qrot([s[3], s[4], s[5], s[6]], lp));
                    let labels = [
                        "position x",
                        "position y",
                        "position z",
                        "velocity x",
                        "velocity y",
                        "velocity z",
                        "acceleration x",
                        "acceleration y",
                        "acceleration z",
                        "speed |v|",
                        "displacement x",
                        "displacement y",
                        "displacement z",
                    ];
                    let units = ["m", "m", "m", "m/s", "m/s", "m/s", "m/s²", "m/s²", "m/s²", "m/s", "m", "m", "m"];
                    for k in 0..13 {
                        cx.ch(name, labels[k], units[k], Probe::Point(b, lp, k, w0));
                    }
                    cx.visuals.push(Visual::Marker {
                        at: Anchor { body: b, local: lp },
                        comp: comp.id,
                        name: name.into(),
                        kind: '⌖',
                    });
                }
                Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) => cx.node_disp_channels(name, "node", n),
                Ref::Set(s) => {
                    let s = s.clone();
                    cx.set_channels(name, "area", &s);
                    cx.visuals.push(Visual::Marker {
                        at: Anchor { body: -1, local: s.center },
                        comp: comp.id,
                        name: name.into(),
                        kind: '⌖',
                    });
                }
                _ => return Err("must be connected to a body, node or connection area".into()),
            }
        }
        "relative_probe" => {
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let rp = params::RelativeProbeParams::try_read(p)?;
            let (pa, pb) = (rp.pa, rp.pb);
            let labels = [
                "distance",
                "distance rate",
                "relative position x",
                "relative position y",
                "relative position z",
                "relative velocity x",
                "relative velocity y",
                "relative velocity z",
            ];
            let units = ["m", "m/s", "m", "m", "m", "m/s", "m/s", "m/s"];
            for k in 0..8 {
                cx.ch(name, labels[k], units[k], Probe::Relative(ia, pa, ib, pb, k));
            }
        }
        "beam_stress" => {
            let parts = Arc::new(cx.beam_parts.clone());
            if parts.is_empty() {
                return Err("needs at least one FE Line Part with beam elements".into());
            }
            let bs = params::BeamStressParams::try_read(p)?;
            cx.ch(name, "max. beam stress (axial + bending)", "Pa", Probe::BeamStressLoc(parts.clone(), bs.t_skip, 0));
            cx.ch(name, "max. beam stress x", "m", Probe::BeamStressLoc(parts.clone(), bs.t_skip, 1));
            cx.ch(name, "max. beam stress y", "m", Probe::BeamStressLoc(parts.clone(), bs.t_skip, 2));
            cx.ch(name, "max. beam stress z", "m", Probe::BeamStressLoc(parts, bs.t_skip, 3));
        }
        "energy_probe" => {
            // Live energy channels (kinetic, gravitational, linear springs); post-run
            // `mechviz::append_energy_balance_channels` augments `"total mechanical energy"` with
            // FE strain energy, bushings, and force-table springs, and appends `"FE strain energy"`,
            // `"connector elastic energy"`, `"source work"`, `"dissipated energy"`,
            // `"energy balance residual"`, and split translational/rotational constraint violations.
            for (k, (l, u)) in [
                ("kinetic energy (bodies)", "J"),
                ("kinetic energy (shafts)", "J"),
                ("potential energy (gravity)", "J"),
                ("number of contacts", "-"),
                ("total mechanical energy", "J"),
                ("elastic energy (springs)", "J"),
            ]
            .iter()
            .enumerate()
            {
                cx.ch(name, l, u, Probe::Energy(k));
            }
            // solver diagnostics, constraint drift and contact statistics of the whole model
            let diag = [
                ("Newton iterations per step", "-"),
                ("linear solver iterations", "-"),
                ("linear solver residual", "-"),
                ("wall time per step", "s"),
                ("real-time factor (wall time / simulated time)", "-"),
                ("max. constraint violation (all links)", "m"),
                ("max. contact penetration depth", "m"),
                ("max. normal contact force", "N"),
                ("total normal contact force", "N"),
            ];
            for (k, (l, u)) in diag.iter().enumerate() {
                cx.ch(name, l, u, Probe::SysStat(k));
            }
            cx.ch(name, "total tangential contact force", "N", Probe::BodyFriction(-1, 0));
            cx.ch(name, "max. tangential contact force", "N", Probe::BodyFriction(-1, 1));
            cx.ch(name, "sliding contacts", "-", Probe::BodyFriction(-1, 2));
        }
        // consumed when the assembled vehicle is built / evaluated after the run
        k if crate::vehicle::is_subsystem(k) || k == "vehicle_metrics" || crate::wbm_link::is_acoustic(k) => {}
        k if crate::vehicle::is_vehicle_connector(k) => {
            let v = match rf("vehicle") {
                Some(Ref::Vehicle(v)) => v,
                _ => return Err("is not connected to a vehicle".into()),
            };
            crate::vehicle::connect(cx, def.kind, p, v, veh_terrain)?;
        }
        k if crate::wbm_link::is_wbm(k)
            || crate::acoustics1d::is_rayleigh(k)
            || crate::pde::vibroacoustic_cavity::is_cavity(k) =>
        {
            // the part wired to the 'body' interface: a rigid body, or an FE solid or shell part (any of its areas)
            let fe_part = p
                .project
                .connections
                .iter()
                .filter_map(|c| {
                    if c.a.comp == comp.id && c.a.interface == "body" {
                        Some(c.b.comp)
                    } else if c.b.comp == comp.id && c.b.interface == "body" {
                        Some(c.a.comp)
                    } else {
                        None
                    }
                })
                .find(|id| p.project.comp(*id).map(|c| c.kind == "fe_solid" || c.kind == "fe_shell").unwrap_or(false));
            let body = match rf("body") {
                Some(Ref::Frame(FrameRef::Body(b))) => Some(b),
                Some(Ref::Frame(FrameRef::Ground)) | None => None,
                Some(_) if fe_part.is_some() => None,
                Some(_) => {
                    return Err(
                        "the body interface must be connected to a rigid body or to an FE Solid or Shell Part".into()
                    );
                }
            };
            let info = body.map(|b| {
                let (sh, d) = cx.body_shape.get(&b).copied().unwrap_or((0, [0.2; 3]));
                (b, sh, d)
            });
            cx.analyses.push(AnalysisReq { comp: comp.id, body: info, fe: fe_part });
        }
        _ => {}
    }
    Ok(())
}

fn anchor_local(cx: &mut Ctx, body: i32, world: [f64; 3]) -> [f64; 3] {
    if body < 0 {
        return world;
    }
    let s = cx.sim.body_get(body);
    qrot([s[3], -s[4], -s[5], -s[6]], sub(world, [s[0], s[1], s[2]]))
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = norm(v);
    if n > 1e-12 { scale(v, 1.0 / n) } else { [0.0, 0.0, 1.0] }
}

fn body_pose(cx: &mut Ctx, body: i32) -> ([f64; 3], [f64; 4]) {
    if body < 0 {
        return ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    }
    let s = cx.sim.body_get(body);
    ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
}

fn ortho_plane_from_centers(w: [f64; 3], ca: [f64; 3], cb: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let d = sub(cb, ca);
    let e = sub(d, scale(w, dot3(d, w)));
    let u = if norm(e) > 1e-9 {
        scale(e, 1.0 / norm(e))
    } else {
        let h = if w[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        unit3(cross(h, w))
    };
    (u, cross(w, u))
}

fn body_has_gear_asset(cx: &Ctx, p: &P, body: i32) -> bool {
    if body < 0 {
        return false;
    }
    let Some(comp_id) = cx.visuals.iter().find_map(|v| match v {
        Visual::Body { id, comp, .. } if *id == body => Some(*comp),
        _ => None,
    }) else {
        return false;
    };
    let Some(body_comp) = p.project.comp(comp_id) else {
        return false;
    };
    let Some(gr) = &body_comp.geom else {
        return false;
    };
    let Some(asset) = p.project.geometry(gr.asset_id) else {
        return false;
    };
    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    asset.gear_min_module_m(&env).is_some()
}

#[allow(clippy::too_many_arguments)]
fn emit_body_gear_mesh(
    cx: &mut Ctx,
    comp_id: u32,
    body: i32,
    name: String,
    mut mesh: crate::gears::mesh3d::GearMesh3D,
    origin_w: [f64; 3],
    u_w: [f64; 3],
    v_w: [f64; 3],
    w_w: [f64; 3],
    color: [u8; 3],
) {
    let (origin_loc, u_loc, v_loc, w_loc) = if body >= 0 {
        let (bp, bq) = body_pose(cx, body);
        let q_inv = [bq[0], -bq[1], -bq[2], -bq[3]];
        (
            qrot(q_inv, sub(origin_w, bp)),
            qrot(q_inv, u_w),
            qrot(q_inv, v_w),
            qrot(q_inv, w_w),
        )
    } else {
        (origin_w, u_w, v_w, w_w)
    };
    crate::gears::mesh3d::transform_mesh(&mut mesh, origin_loc, u_loc, v_loc, w_loc);
    let surf = Arc::new(mesh.to_trisurf());
    let visual_body = if body >= 0 {
        body
    } else {
        let idx = cx.gear_preview_drives.len();
        cx.gear_preview_drives.push(GearPreviewDrive {
            housing_body: -1,
            base_pos: [0.0; 3],
            base_rot: [1.0, 0.0, 0.0, 0.0],
            spin_shaft: -1,
            spin_scale: 0.0,
            orbit: None,
        });
        -(idx as i32) - 2
    };
    cx.visuals.push(Visual::GearMesh { body: visual_body, comp: comp_id, surf, color, name });
}

/// Converts a right-handed orthonormal frame `(u, v, w)` (local X, Y, Z axes in parent/world
/// coordinates) to a unit quaternion `[w, x, y, z]` using Shepperd's numerically stable branch
/// selection.
fn basis_to_quat(u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> [f64; 4] {
    let (m00, m01, m02) = (u[0], v[0], w[0]);
    let (m10, m11, m12) = (u[1], v[1], w[1]);
    let (m20, m21, m22) = (u[2], v[2], w[2]);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).max(0.0).sqrt();
        if s > 1e-12 {
            [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    } else if m00 >= m11 && m00 >= m22 {
        let s = 2.0 * (1.0 + m00 - m11 - m22).max(0.0).sqrt();
        if s > 1e-12 {
            [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    } else if m11 >= m22 {
        let s = 2.0 * (1.0 + m11 - m00 - m22).max(0.0).sqrt();
        if s > 1e-12 {
            [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    } else {
        let s = 2.0 * (1.0 + m22 - m00 - m11).max(0.0).sqrt();
        if s > 1e-12 {
            [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Caps preview display tooth counts when `max(z1, z2) > 120` (for extreme 0D reductions such as
/// `20:400` or `20:2400`) while scaling `mn` proportionally to preserve pitch radii / center
/// distance. For normal gears (`max(z1, z2) <= 120`), returns exact `(z1, z2, mn)`.
fn cap_preview_teeth(z1: u32, z2: u32, mn: f64, is_internal: bool) -> (u32, u32, f64) {
    let z1 = z1.max(6);
    let z2 = z2.max(6);
    if z1.max(z2) <= 120 {
        if is_internal && z1 == z2 {
            return (z1, z2 + 6, mn);
        }
        return (z1, z2, mn);
    }
    let scale = 120.0 / (z1.max(z2) as f64);
    let mut z1_v = ((z1 as f64) * scale).round().clamp(12.0, 120.0) as u32;
    let mut z2_v = ((z2 as f64) * scale).round().clamp(12.0, 120.0) as u32;
    if is_internal && z1_v == z2_v {
        if z2 >= z1 {
            z1_v = z1_v.saturating_sub(6).max(6);
        } else {
            z2_v = z2_v.saturating_sub(6).max(6);
        }
    }
    let mn_v = if is_internal {
        mn * (z1.max(z2) as f64) / (z1_v.max(z2_v) as f64)
    } else {
        mn * ((z1 + z2) as f64) / ((z1_v + z2_v) as f64)
    };
    (z1_v, z2_v, mn_v)
}

/// Caps preview tooth counts for a planetary set (`z_sun`, `z_planet`, `z_ring`) when `z_ring > 120`,
/// maintaining the coaxial pitch relation `z_r_vis = z_s_vis + 2 * z_p_vis` and scaling `mn` to
/// preserve overall ring pitch radius.
fn cap_preview_planetary_teeth(z_s: u32, z_p: u32, z_r: u32, mn: f64) -> (u32, u32, u32, f64) {
    let z_s = z_s.max(6);
    let z_p = z_p.max(6);
    let z_r = z_r.max(z_s + 12);
    if z_r <= 120 {
        return (z_s, z_p, z_r, mn);
    }
    let scale = 120.0 / (z_r as f64);
    let z_s_v = ((z_s as f64) * scale).round().clamp(12.0, 96.0) as u32;
    let max_p = ((120 - z_s_v) / 2).max(12);
    let z_p_v = ((z_p as f64) * scale).round().clamp(12.0, max_p as f64) as u32;
    let z_r_v = z_s_v + 2 * z_p_v;
    let mn_v = mn * (z_r as f64) / (z_r_v as f64);
    (z_s_v, z_p_v, z_r_v, mn_v)
}

fn emit_driven_gear_mesh(
    cx: &mut Ctx,
    comp_id: u32,
    name: String,
    mesh: crate::gears::mesh3d::GearMesh3D,
    drive: GearPreviewDrive,
    color: [u8; 3],
) {
    let r_ext = mesh.tip_radius_m.max(mesh.pitch_radius_m).max(0.01);
    let p_loc = if let Some(ref orb) = drive.orbit {
        let (sa, ca) = orb.theta0.sin_cos();
        [
            orb.orbit_center[0] + orb.orbit_radius * (ca * orb.orbit_u[0] + sa * orb.orbit_v[0]),
            orb.orbit_center[1] + orb.orbit_radius * (ca * orb.orbit_u[1] + sa * orb.orbit_v[1]),
            orb.orbit_center[2] + orb.orbit_radius * (ca * orb.orbit_u[2] + sa * orb.orbit_v[2]),
        ]
    } else {
        drive.base_pos
    };
    let rest_pos = if drive.housing_body >= 0 {
        let (bp, bq) = body_pose(cx, drive.housing_body);
        add(bp, qrot(bq, p_loc))
    } else {
        p_loc
    };
    cx.pts.push([rest_pos[0] - r_ext, rest_pos[1] - r_ext, rest_pos[2] - r_ext]);
    cx.pts.push([rest_pos[0] + r_ext, rest_pos[1] + r_ext, rest_pos[2] + r_ext]);
    let idx = cx.gear_preview_drives.len();
    cx.gear_preview_drives.push(drive);
    let placeholder_body = -(idx as i32) - 2;
    let surf = Arc::new(mesh.to_trisurf());
    cx.visuals.push(Visual::GearMesh {
        body: placeholder_body,
        comp: comp_id,
        surf,
        color,
        name,
    });
}

/// Builds a cylindrical gear preview mesh pair `(mesh_a, off_a_along_u)` and `(mesh_b, off_b_along_u)`
/// in the standard local gear frame (axis +Z, line of centers along +X).
#[allow(clippy::too_many_arguments)]
fn build_cylindrical_preview_meshes(
    z1: u32,
    z2: u32,
    mn: f64,
    alpha_n_deg: f64,
    beta_deg: f64,
    face_width_m: f64,
    x1: f64,
    x2: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    is_internal: bool,
    tooth_form: crate::gears::involute::ToothForm,
    micro: crate::gears::involute::MicroGeometry,
    bore_ratio: f64,
) -> Option<((crate::gears::mesh3d::GearMesh3D, f64), (crate::gears::mesh3d::GearMesh3D, f64))> {
    use crate::gears::involute::GearMaterial;
    use crate::gears::mesh3d::{GearSolidSpec, build_gear_mesh};

    let (z1_v, z2_v, mn_v) = cap_preview_teeth(z1, z2, mn, is_internal);
    let fw = face_width_m.max(0.001);
    let (pair_opt, swapped) = build_cylindrical_pair(
        z1_v,
        z2_v,
        mn_v,
        alpha_n_deg,
        beta_deg,
        fw,
        x1,
        x2,
        ha_star,
        hf_star,
        rho_fp_star,
        is_internal,
        tooth_form,
        GearMaterial::case_hardened_steel(),
        micro,
    );
    let pair = pair_opt?;
    let geom = pair.geometry().ok()?;
    let (r1, r2) = if swapped { (geom.rw2_m, geom.rw1_m) } else { (geom.rw1_m, geom.rw2_m) };
    let (mut spec_a, mut spec_b) = if swapped {
        (GearSolidSpec::from_pair(&pair, false).ok()?, GearSolidSpec::from_pair(&pair, true).ok()?)
    } else {
        (GearSolidSpec::from_pair(&pair, true).ok()?, GearSolidSpec::from_pair(&pair, false).ok()?)
    };
    let br = bore_ratio.clamp(0.0, 0.85);
    if !spec_a.is_internal {
        let r_root = (r1 - (spec_a.hf_star - spec_a.profile_shift) * mn_v).max(0.0);
        spec_a.bore_radius_m = br * r_root.min(r1);
    }
    if !spec_b.is_internal {
        let r_root = (r2 - (spec_b.hf_star - spec_b.profile_shift) * mn_v).max(0.0);
        spec_b.bore_radius_m = br * r_root.min(r2);
    }
    let mesh_a = build_gear_mesh(&spec_a).ok()?;
    let mesh_b = build_gear_mesh(&spec_b).ok()?;
    let (off_a, off_b) = if !is_internal {
        (0.0, r1 + r2)
    } else if !swapped {
        (0.0, -(r2 - r1))
    } else {
        (-(r1 - r2), 0.0)
    };
    Some(((mesh_a, off_a), (mesh_b, off_b)))
}

/// Builds an intersecting bevel gear preview pair positioned about their shared pitch-cone apex
/// at `[0, 0, 0]`, returning `((mesh_a, pos_a_rel_apex, rot_a), (mesh_b, pos_b_rel_apex, rot_b))`.
#[allow(clippy::too_many_arguments)]
fn build_bevel_preview_meshes(
    z1: u32,
    z2: u32,
    mn: f64,
    alpha_n_deg: f64,
    spiral_deg: f64,
    face_width_m: f64,
    x1: f64,
    x2: f64,
    ha_star: f64,
    hf_star: f64,
    micro: crate::gears::involute::MicroGeometry,
    bore_ratio: f64,
    w1_in: [f64; 3],
    w2_in: [f64; 3],
) -> Option<(
    (crate::gears::mesh3d::GearMesh3D, [f64; 3], [f64; 4]),
    (crate::gears::mesh3d::GearMesh3D, [f64; 3], [f64; 4]),
)> {
    use crate::gears::mesh3d::{BevelGearSolidSpec, build_bevel_gear_mesh};
    use std::f64::consts::{FRAC_PI_2, PI};

    let (z1_v, z2_v, mn_v) = cap_preview_teeth(z1, z2, mn, false);
    let w1 = unit3(w1_in);
    let mut w2 = unit3(w2_in);
    let mut sigma = dot3(w1, w2).clamp(-0.999, 0.999).acos();
    if !(sigma > 0.15 && sigma < PI - 0.15) {
        w2 = ortho_plane_from_centers(w1, [0.0; 3], [0.0, 1.0, 0.0]).0;
        sigma = FRAC_PI_2;
    }
    let ratio = (z2_v as f64) / (z1_v as f64);
    let mut delta_1 = (sigma.sin() / (ratio + sigma.cos())).atan();
    let mut delta_2 = sigma - delta_1;
    if !(delta_1 > 0.06 && delta_1 < FRAC_PI_2 - 0.03 && delta_2 > 0.06 && delta_2 < FRAC_PI_2 - 0.03) {
        w2 = ortho_plane_from_centers(w1, [0.0; 3], w2).0;
        sigma = FRAC_PI_2;
        delta_1 = (1.0 / ratio).atan();
        delta_2 = sigma - delta_1;
    }

    let r_e1 = 0.5 * (z1_v as f64) * mn_v;
    let r_e2 = 0.5 * (z2_v as f64) * mn_v;
    let r_cone_e = r_e1 / delta_1.sin().max(1e-6);
    let z_apex_1 = r_cone_e * delta_1.cos();
    let z_apex_2 = r_cone_e * delta_2.cos();
    let fw = face_width_m.max(0.001).min(0.45 * r_cone_e);
    let br = bore_ratio.clamp(0.0, 0.85);

    let spec_a = BevelGearSolidSpec {
        z: z1_v,
        z_mate: z2_v,
        module_m: mn_v,
        shaft_angle_rad: sigma,
        pressure_angle_rad: alpha_n_deg.clamp(10.0, 35.0).to_radians(),
        spiral_angle_rad: spiral_deg.clamp(-45.0, 45.0).to_radians(),
        face_width_m: fw,
        profile_shift: x1,
        ha_star,
        hf_star,
        backlash_m: 0.5 * micro.backlash_m,
        tip_relief_m: micro.tip_relief_pinion_m,
        lead_crowning_m: micro.lead_crowning_m,
        bore_radius_m: br * r_e1,
        phase_rad: 0.0,
    };
    let spec_b = BevelGearSolidSpec {
        z: z2_v,
        z_mate: z1_v,
        module_m: mn_v,
        shaft_angle_rad: sigma,
        pressure_angle_rad: alpha_n_deg.clamp(10.0, 35.0).to_radians(),
        spiral_angle_rad: -spiral_deg.clamp(-45.0, 45.0).to_radians(),
        face_width_m: fw,
        profile_shift: x2,
        ha_star,
        hf_star,
        backlash_m: 0.5 * micro.backlash_m,
        tip_relief_m: micro.tip_relief_wheel_m,
        lead_crowning_m: micro.lead_crowning_m,
        bore_radius_m: br * r_e2,
        phase_rad: PI / (z2_v as f64),
    };
    let mesh_a = build_bevel_gear_mesh(&spec_a).ok()?;
    let mesh_b = build_bevel_gear_mesh(&spec_b).ok()?;

    let d12 = dot3(w1, w2);
    let u1 = unit3(sub(scale(w1, d12), w2));
    let v1 = cross(w1, u1);
    let u2 = unit3(sub(scale(w2, d12), w1));
    let v2 = cross(w2, u2);
    let pos1 = scale(w1, -z_apex_1);
    let pos2 = scale(w2, -z_apex_2);
    let rot1 = basis_to_quat(u1, v1, w1);
    let rot2 = basis_to_quat(u2, v2, w2);
    Some(((mesh_a, pos1, rot1), (mesh_b, pos2, rot2)))
}

struct PlanetaryPreviewSet {
    sun: crate::gears::mesh3d::GearMesh3D,
    planets: Vec<(crate::gears::mesh3d::GearMesh3D, f64)>,
    ring: crate::gears::mesh3d::GearMesh3D,
    orbit_radius: f64,
    spin_ratio_rel_carrier: f64,
}

#[allow(clippy::too_many_arguments)]
fn build_planetary_preview_meshes(
    z_s: u32,
    z_p: u32,
    z_r: u32,
    n_planets: u32,
    mn: f64,
    alpha_n_deg: f64,
    beta_deg: f64,
    face_width_m: f64,
    x_s: f64,
    x_p: f64,
    x_r: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    tooth_form: crate::gears::involute::ToothForm,
    micro: crate::gears::involute::MicroGeometry,
) -> Option<PlanetaryPreviewSet> {
    use crate::gears::involute::ToothForm;
    use crate::gears::mesh3d::{GearSolidSpec, build_gear_mesh};
    use std::f64::consts::{PI, TAU};

    let (z_s_v, z_p_v, z_r_v, mn_v) = cap_preview_planetary_teeth(z_s, z_p, z_r, mn);
    let fw = face_width_m.max(0.001);
    let alpha_rad = alpha_n_deg.clamp(10.0, 35.0).to_radians();
    let beta_rad = if tooth_form == ToothForm::Spur {
        0.0
    } else {
        beta_deg.clamp(-45.0, 45.0).to_radians()
    };
    let herringbone = tooth_form == ToothForm::Herringbone;
    let mt_v = mn_v / beta_rad.cos().max(1e-3);
    let r_s = 0.5 * (z_s_v as f64) * mt_v;
    let r_p = 0.5 * (z_p_v as f64) * mt_v;
    let r_root_s = (r_s - (hf_star - x_s) * mn_v).max(0.0);
    let r_root_p = (r_p - (hf_star - x_p) * mn_v).max(0.0);

    let sun_spec = GearSolidSpec {
        z: z_s_v,
        module_n_m: mn_v,
        pressure_angle_n_rad: alpha_rad,
        helix_angle_rad: beta_rad,
        herringbone,
        is_internal: false,
        face_width_m: fw,
        profile_shift: x_s,
        ha_star,
        hf_star,
        rho_fp_star,
        backlash_m: 0.5 * micro.backlash_m,
        tip_relief_m: micro.tip_relief_pinion_m,
        tip_relief_length_frac: micro.tip_relief_length_frac,
        tip_relief_exponent: micro.tip_relief_exponent,
        root_relief_m: micro.root_relief_pinion_m,
        profile_crowning_m: micro.profile_crowning_m,
        lead_crowning_m: micro.lead_crowning_m,
        end_relief_m: micro.end_relief_m,
        helix_slope_mod_m: micro.helix_slope_mod_m,
        tip_chamfer_m: micro.tip_chamfer_m,
        edge_chamfer_m: micro.edge_chamfer_m,
        bore_radius_m: 0.25 * r_root_s.min(r_s),
        phase_rad: 0.0,
        ..Default::default()
    };
    let sun = build_gear_mesh(&sun_spec).ok()?;

    let np = n_planets.clamp(1, 8);
    let mut planets = Vec::with_capacity(np as usize);
    for p in 0..np {
        let theta0 = TAU * (p as f64) / (np as f64);
        // External mesh between sun (tooth #0 at world angle 0 -> -theta0 in planet frame) and planet:
        let phase_p = PI - PI / (z_p_v as f64) + theta0 * (z_s_v as f64) / (z_p_v as f64);
        let planet_spec = GearSolidSpec {
            z: z_p_v,
            module_n_m: mn_v,
            pressure_angle_n_rad: alpha_rad,
            helix_angle_rad: -beta_rad,
            herringbone,
            is_internal: false,
            face_width_m: fw,
            profile_shift: x_p,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m: 0.5 * micro.backlash_m,
            tip_relief_m: micro.tip_relief_wheel_m,
            tip_relief_length_frac: micro.tip_relief_length_frac,
            tip_relief_exponent: micro.tip_relief_exponent,
            root_relief_m: micro.root_relief_wheel_m,
            profile_crowning_m: micro.profile_crowning_m,
            lead_crowning_m: micro.lead_crowning_m,
            end_relief_m: micro.end_relief_m,
            helix_slope_mod_m: 0.0,
            tip_chamfer_m: micro.tip_chamfer_m,
            edge_chamfer_m: micro.edge_chamfer_m,
            bore_radius_m: 0.25 * r_root_p.min(r_p),
            phase_rad: phase_p,
            ..Default::default()
        };
        if let Ok(mesh_p) = build_gear_mesh(&planet_spec) {
            planets.push((mesh_p, theta0));
        }
    }

    // Internal ring meshes with planet #0 at angle 0 (same helix hand as planet)
    let phase_p0 = PI - PI / (z_p_v as f64);
    let phase_ring = -PI / (z_r_v as f64) + phase_p0 * (z_p_v as f64) / (z_r_v as f64);
    let ring_spec = GearSolidSpec {
        z: z_r_v,
        module_n_m: mn_v,
        pressure_angle_n_rad: alpha_rad,
        helix_angle_rad: -beta_rad,
        herringbone,
        is_internal: true,
        face_width_m: fw,
        profile_shift: x_r,
        ha_star,
        hf_star,
        rho_fp_star,
        backlash_m: 0.5 * micro.backlash_m,
        tip_relief_m: micro.tip_relief_wheel_m,
        tip_relief_length_frac: micro.tip_relief_length_frac,
        tip_relief_exponent: micro.tip_relief_exponent,
        root_relief_m: micro.root_relief_wheel_m,
        profile_crowning_m: micro.profile_crowning_m,
        lead_crowning_m: micro.lead_crowning_m,
        end_relief_m: micro.end_relief_m,
        helix_slope_mod_m: 0.0,
        tip_chamfer_m: micro.tip_chamfer_m,
        edge_chamfer_m: micro.edge_chamfer_m,
        rim_thickness_m: 2.5 * mn_v,
        phase_rad: phase_ring,
        ..Default::default()
    };
    let ring = build_gear_mesh(&ring_spec).ok()?;

    Some(PlanetaryPreviewSet {
        sun,
        planets,
        ring,
        orbit_radius: r_s + r_p,
        spin_ratio_rel_carrier: -(z_s_v as f64) / (z_p_v as f64),
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_cylindrical_driven_pair(
    cx: &mut Ctx,
    comp_id: u32,
    name: &str,
    housing_body: i32,
    origin_loc: [f64; 3],
    u_loc: [f64; 3],
    v_loc: [f64; 3],
    w_loc: [f64; 3],
    s_a: i32,
    s_b: i32,
    spin_scale_a: f64,
    spin_scale_b: f64,
    z1: u32,
    z2: u32,
    mn: f64,
    alpha_n_deg: f64,
    beta_deg: f64,
    face_width_m: f64,
    x1: f64,
    x2: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    is_internal: bool,
    tooth_form: crate::gears::involute::ToothForm,
    micro: crate::gears::involute::MicroGeometry,
) {
    let Some(((mesh_a, off_a), (mesh_b, off_b))) = build_cylindrical_preview_meshes(
        z1,
        z2,
        mn,
        alpha_n_deg,
        beta_deg,
        face_width_m,
        x1,
        x2,
        ha_star,
        hf_star,
        rho_fp_star,
        is_internal,
        tooth_form,
        micro,
        0.25,
    ) else {
        return;
    };
    let base_rot = basis_to_quat(u_loc, v_loc, w_loc);
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} (pinion)"),
        mesh_a,
        GearPreviewDrive {
            housing_body,
            base_pos: add(origin_loc, scale(u_loc, off_a)),
            base_rot,
            spin_shaft: s_a,
            spin_scale: spin_scale_a,
            orbit: None,
        },
        [168, 178, 192],
    );
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} ({})", if is_internal { "ring" } else { "wheel" }),
        mesh_b,
        GearPreviewDrive {
            housing_body,
            base_pos: add(origin_loc, scale(u_loc, off_b)),
            base_rot,
            spin_shaft: s_b,
            spin_scale: spin_scale_b,
            orbit: None,
        },
        [138, 152, 170],
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_bevel_driven_pair(
    cx: &mut Ctx,
    comp_id: u32,
    name: &str,
    housing_body: i32,
    apex_loc: [f64; 3],
    w1: [f64; 3],
    w2: [f64; 3],
    s_a: i32,
    s_b: i32,
    spin_scale_a: f64,
    spin_scale_b: f64,
    z1: u32,
    z2: u32,
    mn: f64,
    alpha_n_deg: f64,
    spiral_deg: f64,
    face_width_m: f64,
    x1: f64,
    x2: f64,
    ha_star: f64,
    hf_star: f64,
    micro: crate::gears::involute::MicroGeometry,
) {
    let Some(((mesh_a, pos_a, rot_a), (mesh_b, pos_b, rot_b))) = build_bevel_preview_meshes(
        z1,
        z2,
        mn,
        alpha_n_deg,
        spiral_deg,
        face_width_m,
        x1,
        x2,
        ha_star,
        hf_star,
        micro,
        0.25,
        w1,
        w2,
    ) else {
        return;
    };
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} (pinion)"),
        mesh_a,
        GearPreviewDrive {
            housing_body,
            base_pos: add(apex_loc, pos_a),
            base_rot: rot_a,
            spin_shaft: s_a,
            spin_scale: spin_scale_a,
            orbit: None,
        },
        [168, 178, 192],
    );
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} (wheel)"),
        mesh_b,
        GearPreviewDrive {
            housing_body,
            base_pos: add(apex_loc, pos_b),
            base_rot: rot_b,
            spin_shaft: s_b,
            spin_scale: spin_scale_b,
            orbit: None,
        },
        [138, 152, 170],
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_planetary_driven_set(
    cx: &mut Ctx,
    comp_id: u32,
    name: &str,
    origin_loc: [f64; 3],
    s_c: i32,
    s_r: i32,
    s_s: i32,
    z_s: u32,
    z_p: u32,
    z_r: u32,
    n_planets: u32,
    mn: f64,
    alpha_n_deg: f64,
    beta_deg: f64,
    face_width_m: f64,
    x_s: f64,
    x_p: f64,
    x_r: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    tooth_form: crate::gears::involute::ToothForm,
    micro: crate::gears::involute::MicroGeometry,
) {
    let Some(set) = build_planetary_preview_meshes(
        z_s,
        z_p,
        z_r,
        n_planets,
        mn,
        alpha_n_deg,
        beta_deg,
        face_width_m,
        x_s,
        x_p,
        x_r,
        ha_star,
        hf_star,
        rho_fp_star,
        tooth_form,
        micro,
    ) else {
        return;
    };
    let u = [1.0, 0.0, 0.0];
    let v = [0.0, 1.0, 0.0];
    let w = [0.0, 0.0, 1.0];
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} (sun)"),
        set.sun,
        GearPreviewDrive {
            housing_body: -1,
            base_pos: origin_loc,
            base_rot: [1.0, 0.0, 0.0, 0.0],
            spin_shaft: s_s,
            spin_scale: 1.0,
            orbit: None,
        },
        [182, 174, 152],
    );
    for (idx, (mesh_p, theta0)) in set.planets.into_iter().enumerate() {
        let (hs, hc) = (0.5 * theta0).sin_cos();
        let base_rot_p = [hc, 0.0, 0.0, hs];
        emit_driven_gear_mesh(
            cx,
            comp_id,
            format!("{name} (planet {})", idx + 1),
            mesh_p,
            GearPreviewDrive {
                housing_body: -1,
                base_pos: origin_loc,
                base_rot: base_rot_p,
                spin_shaft: -1,
                spin_scale: 0.0,
                orbit: Some(GearOrbitDrive {
                    carrier_shaft: s_c,
                    sun_shaft: s_s,
                    orbit_center: origin_loc,
                    orbit_u: u,
                    orbit_v: v,
                    orbit_w: w,
                    orbit_radius: set.orbit_radius,
                    theta0,
                    spin_ratio_rel_carrier: set.spin_ratio_rel_carrier,
                }),
            },
            [156, 170, 188],
        );
    }
    emit_driven_gear_mesh(
        cx,
        comp_id,
        format!("{name} (ring)"),
        set.ring,
        GearPreviewDrive {
            housing_body: -1,
            base_pos: origin_loc,
            base_rot: [1.0, 0.0, 0.0, 0.0],
            spin_shaft: s_r,
            spin_scale: 1.0,
            orbit: None,
        },
        [124, 138, 156],
    );
}

fn resolve_gear_preview_spec(
    comp: &crate::model::Component,
    gp: &params::GearParams,
    ratio: f64,
) -> (u32, u32, f64, f64, bool, crate::gears::involute::ToothForm, f64, f64, crate::gears::involute::MicroGeometry) {
    use crate::gears::involute::ToothForm;
    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

    let legacy = gear_uses_legacy_sizing(comp, "Ratio", &["ratio"], &["teeth_in", "teeth_out"]);
    let tf_cyl = gear_effective_tooth_form(comp, gp.helix_angle_deg);
    let helix_deg = if tf_cyl == ToothForm::Spur { 0.0 } else { gp.helix_angle_deg.clamp(-45.0, 45.0) };
    let alpha_deg = gp.pressure_angle_deg.clamp(10.0, 35.0);
    let tip_b = if comp.params.contains_key("tip_relief_b_um") { gp.tip_relief_b_um } else { gp.tip_relief_um };
    let micro = build_micro_geometry(
        crate::gears::nvh::gear_microgeometry_enabled(comp),
        gp.tip_relief_um,
        tip_b,
        gp.tip_relief_len_frac,
        gp.tip_relief_exp,
        gp.root_relief_um,
        gp.root_relief_b_um,
        gp.profile_crowning_um,
        gp.lead_crowning_um,
        gp.end_relief_um,
        gp.helix_slope_um,
        gp.misalignment_mrad,
        gp.backlash_mm,
        gp.tip_chamfer_mm,
        gp.edge_chamfer_mm,
    );
    let (z1, z2, mn, fw, is_internal) = if legacy {
        let zi_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
        let zo_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
        let zi = if zi_raw >= 6 { Some(zi_raw as u32) } else { None };
        let zo = if zo_raw >= 6 { Some(zo_raw as u32) } else { None };
        let (z1, z2) = match (zi, zo) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                let r = ratio.abs().max(1e-4);
                let z1 = 20u32;
                let z2 = ((z1 as f64) / r).round().max(12.0) as u32;
                (z1, z2)
            }
        };
        let is_int = if !comp.params.contains_key("sizing") && comp.params.contains_key("internal") {
            gp.internal
        } else {
            ratio > 0.0
        };
        let mn = if comp.params.contains_key("module_mm") && gp.module_mm > 0.0 {
            (gp.module_mm * 1e-3).max(1e-4)
        } else {
            0.003
        };
        let fw = if comp.params.contains_key("face_width_mm") && gp.face_width_mm > 0.0 {
            (gp.face_width_mm * 1e-3).max(0.002)
        } else {
            (10.0 * mn).clamp(0.010, 0.12)
        };
        (z1, z2, mn, fw, is_int)
    } else {
        let z1 = gp.teeth_in.max(6) as u32;
        let z2 = gp.teeth_out.max(6) as u32;
        let mn = (gp.module_mm * 1e-3).max(1e-4);
        let fw = (gp.face_width_mm * 1e-3).max(0.002);
        (z1, z2, mn, fw, gp.internal)
    };
    (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro)
}

fn resolve_gearbox_preview_spec(
    comp: &crate::model::Component,
    gp: &params::GearboxParams,
    ratio: f64,
    is_angled: bool,
) -> (u32, u32, f64, f64, bool, crate::gears::involute::ToothForm, f64, f64, crate::gears::involute::MicroGeometry) {
    use crate::gears::involute::ToothForm;
    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

    let legacy = gear_uses_legacy_sizing(comp, "Ratio", &["ratio"], &["teeth_in", "teeth_out"]);
    let tf_cyl = gear_effective_tooth_form(comp, gp.helix_angle_deg);
    let helix_deg = if !is_angled && tf_cyl == ToothForm::Spur {
        0.0
    } else {
        gp.helix_angle_deg.clamp(-45.0, 45.0)
    };
    let alpha_deg = gp.pressure_angle_deg.clamp(10.0, 35.0);
    let tip_b = if comp.params.contains_key("tip_relief_b_um") { gp.tip_relief_b_um } else { gp.tip_relief_um };
    let micro = build_micro_geometry(
        crate::gears::nvh::gear_microgeometry_enabled(comp),
        gp.tip_relief_um,
        tip_b,
        gp.tip_relief_len_frac,
        gp.tip_relief_exp,
        gp.root_relief_um,
        gp.root_relief_b_um,
        gp.profile_crowning_um,
        gp.lead_crowning_um,
        gp.end_relief_um,
        gp.helix_slope_um,
        gp.misalignment_mrad,
        gp.backlash_mm,
        gp.tip_chamfer_mm,
        gp.edge_chamfer_mm,
    );
    let (z1, z2, mn, fw, is_internal) = if legacy {
        let zi_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
        let zo_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
        let zi = if zi_raw >= 6 { Some(zi_raw as u32) } else { None };
        let zo = if zo_raw >= 6 { Some(zo_raw as u32) } else { None };
        let (z1, z2) = match (zi, zo) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                let r = ratio.abs().max(1e-4);
                let z1 = 20u32;
                let z2 = ((z1 as f64) / r).round().max(12.0) as u32;
                (z1, z2)
            }
        };
        let is_int = if is_angled {
            false
        } else if !comp.params.contains_key("sizing") && comp.params.contains_key("internal") {
            gp.internal
        } else {
            ratio > 0.0
        };
        let mn = if comp.params.contains_key("module_mm") && gp.module_mm > 0.0 {
            (gp.module_mm * 1e-3).max(1e-4)
        } else {
            0.003
        };
        let fw = if comp.params.contains_key("face_width_mm") && gp.face_width_mm > 0.0 {
            (gp.face_width_mm * 1e-3).max(0.002)
        } else {
            (10.0 * mn).clamp(0.010, 0.12)
        };
        (z1, z2, mn, fw, is_int)
    } else {
        let z1 = gp.teeth_in.max(6) as u32;
        let z2 = gp.teeth_out.max(6) as u32;
        let mn = (gp.module_mm * 1e-3).max(1e-4);
        let fw = (gp.face_width_mm * 1e-3).max(0.002);
        (z1, z2, mn, fw, !is_angled && gp.internal)
    };
    (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro)
}

fn resolve_planetary_preview_spec(
    comp: &crate::model::Component,
    pp: &params::PlanetaryParams,
    t0: f64,
) -> (u32, u32, u32, u32, f64, f64, crate::gears::involute::ToothForm, f64, f64, crate::gears::involute::MicroGeometry) {
    use crate::gears::involute::ToothForm;
    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

    let legacy = gear_uses_legacy_sizing(comp, "Ordinary ratio t0", &["t0"], &["teeth_sun", "teeth_ring"]);
    let tf_cyl = gear_effective_tooth_form(comp, pp.helix_angle_deg);
    let helix_deg = if tf_cyl == ToothForm::Spur { 0.0 } else { pp.helix_angle_deg.clamp(-45.0, 45.0) };
    let alpha_deg = pp.pressure_angle_deg.clamp(10.0, 35.0);
    let tip_b = if comp.params.contains_key("tip_relief_b_um") { pp.tip_relief_b_um } else { pp.tip_relief_um };
    let micro = build_micro_geometry(
        crate::gears::nvh::gear_microgeometry_enabled(comp),
        pp.tip_relief_um,
        tip_b,
        pp.tip_relief_len_frac,
        pp.tip_relief_exp,
        pp.root_relief_um,
        pp.root_relief_b_um,
        pp.profile_crowning_um,
        pp.lead_crowning_um,
        pp.end_relief_um,
        pp.helix_slope_um,
        pp.misalignment_mrad,
        pp.backlash_mm,
        pp.tip_chamfer_mm,
        pp.edge_chamfer_mm,
    );
    let (z_s, z_r, n_planets, mn, fw) = if legacy {
        let zs_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_sun", pp.teeth_sun);
        let zr_raw = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_ring", pp.teeth_ring);
        let zs_in = if zs_raw >= 6 { Some(zs_raw as u32) } else { None };
        let zr_in = if zr_raw >= 18 { Some(zr_raw as u32) } else { None };
        let (zs, zr) = match (zs_in, zr_in) {
            (Some(s), Some(r)) if r > s + 6 => (s, r),
            _ => {
                let zs = 24u32;
                let zr = ((zs as f64) * t0.abs().clamp(1.5, 12.0)).round().max(40.0) as u32;
                (zs, zr)
            }
        };
        let np = if comp.params.contains_key("n_planets") { pp.n_planets.clamp(1, 8) as u32 } else { 3 };
        let mn = if comp.params.contains_key("module_mm") && pp.module_mm > 0.0 {
            (pp.module_mm * 1e-3).max(1e-4)
        } else {
            0.0025
        };
        let fw = if comp.params.contains_key("face_width_mm") && pp.face_width_mm > 0.0 {
            (pp.face_width_mm * 1e-3).max(0.002)
        } else {
            0.022
        };
        (zs, zr, np, mn, fw)
    } else {
        let zs = pp.teeth_sun.max(6) as u32;
        let zr = pp.teeth_ring.max(zs as i64 + 12) as u32;
        let np = pp.n_planets.clamp(1, 8) as u32;
        let mn = (pp.module_mm * 1e-3).max(1e-4);
        let fw = (pp.face_width_mm * 1e-3).max(0.002);
        (zs, zr, np, mn, fw)
    };
    let z_p = ((z_r.saturating_sub(z_s)) / 2).max(6);
    (z_s, z_p, z_r, n_planets, mn, fw, tf_cyl, alpha_deg, helix_deg, micro)
}

/// Returns `true` when `visuals` already contains explicit 3D physical geometry (non-point rigid
/// bodies, FE meshes, particles, valvetrains, or terrain). Used by 0D shaft-domain gears
/// (`gear`, `elastic_gear`, `gearbox`, `planetary`) in `"Auto (when no 3D parts)"` mode so
/// synthetic 0D gear previews are only emitted for pure 0D drivelines and never protrude out of
/// 3D robot arms, housings, or casings.
fn has_explicit_3d_parts(visuals: &[Visual]) -> bool {
    visuals.iter().any(|v| {
        matches!(v, Visual::Body { shape, .. } if *shape != 5)
            || matches!(
                v,
                Visual::Mesh { .. }
                    | Visual::Particles { .. }
                    | Visual::Valvetrain { .. }
                    | Visual::Terrain { .. }
            )
    })
}

fn project_has_explicit_3d_parts(project: &Project) -> bool {
    project.components.iter().any(|c| {
        if c.geom.is_some() {
            return true;
        }
        match c.kind.as_str() {
            "body" => !matches!(
                c.params.get("mass_mode"),
                Some(crate::model::Value::Choice(s)) if s == "Point mass"
            ),
            "fe_solid" | "fe_shell" | "fe_beam" | "fe_cable" | "fe_truss" | "fe_hex"
            | "peri_solid" | "sph_fluid" | "mpm_solid" | "gran_cloud" | "vt_valve"
            | "cfd_domain" => true,
            k if k.starts_with("veh_") => true,
            _ => false,
        }
    })
}

fn should_emit_0d_gear_preview(mode: &str, has_3d_parts: bool) -> bool {
    match mode {
        "Always" => true,
        "Off" => false,
        _ => !has_3d_parts,
    }
}

/// Appends static `t = 0` 3D solid gear previews (`Visual::GearMesh` + static poses pushed onto
/// `bodies`) for any gear component (`gear`, `elastic_gear`, `gearbox`, `planetary`, `gear_3d`,
/// `rack_pinion`) in `project` that is not already represented in `visuals`.
///
/// Called by [`crate::run::preview`] on both successful assemblies (for unwired gear components on
/// the canvas) and failed assemblies (incomplete models without shafts/bodies wired yet).
pub fn append_standalone_gear_previews(
    project: &Project,
    visuals: &mut Vec<Visual>,
    bodies: &mut Vec<[f64; 7]>,
    size: &mut f64,
) {
    use crate::gears::involute::ToothForm;
    use crate::gears::mesh3d::{GearMesh3D, GearSolidSpec, RackSolidSpec, build_gear_mesh, build_rack_mesh};
    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};
    use std::collections::HashSet;

    let has_3d_parts = has_explicit_3d_parts(visuals) || project_has_explicit_3d_parts(project);

    let mut represented: HashSet<u32> = HashSet::new();
    for v in visuals.iter() {
        match v {
            Visual::GearMesh { comp, .. } | Visual::Glyph { comp, .. } => {
                represented.insert(*comp);
            }
            _ => {}
        }
    }

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut max_r = 0.0_f64;
    let mut push_static = |comp_id: u32,
                           name: String,
                           mesh: GearMesh3D,
                           pos: [f64; 3],
                           rot: [f64; 4],
                           color: [u8; 3],
                           min_r: f64,
                           visuals: &mut Vec<Visual>,
                           bodies: &mut Vec<[f64; 7]>| {
        let r_ext = mesh.tip_radius_m.max(mesh.pitch_radius_m).max(min_r).max(0.01);
        max_r = max_r.max(r_ext);
        for k in 0..3 {
            lo[k] = lo[k].min(pos[k] - r_ext);
            hi[k] = hi[k].max(pos[k] + r_ext);
        }
        let body_id = bodies.len() as i32;
        bodies.push([pos[0], pos[1], pos[2], rot[0], rot[1], rot[2], rot[3]]);
        let surf = Arc::new(mesh.to_trisurf());
        visuals.push(Visual::GearMesh { body: body_id, comp: comp_id, surf, color, name });
    };

    let mut cursor_z = 0.0_f64;
    for comp in &project.components {
        if represented.contains(&comp.id) {
            continue;
        }
        let p = P { comp, project, case: 0 };
        let name = comp.name.as_str();
        match comp.kind.as_str() {
            "gear" => {
                let Ok(gp) = params::GearParams::try_read(&p) else { continue };
                if !should_emit_0d_gear_preview(&gp.show_3d_preview, has_3d_parts) {
                    continue;
                }
                let ratio = if gear_uses_legacy_sizing(comp, "Ratio", &["ratio"], &["teeth_in", "teeth_out"]) {
                    let zi = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
                    let zo = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
                    crate::mechviz::teeth::speed_ratio(gp.ratio, zi, zo).unwrap_or(-0.5)
                } else if gp.teeth_in > 0 && gp.teeth_out > 0 {
                    (if gp.internal { 1.0 } else { -1.0 }) * (gp.teeth_in as f64) / (gp.teeth_out as f64)
                } else {
                    -0.5
                };
                let (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro) =
                    resolve_gear_preview_spec(comp, &gp, ratio);
                if let Some(((mesh_a, off_a), (mesh_b, off_b))) = build_cylindrical_preview_meshes(
                    z1,
                    z2,
                    mn,
                    alpha_deg,
                    helix_deg,
                    fw,
                    gp.profile_shift_a,
                    gp.profile_shift_b,
                    gp.ha_star,
                    gp.hf_star,
                    gp.rho_fp_star,
                    is_internal,
                    tf_cyl,
                    micro,
                    0.25,
                ) {
                    let id_q = [1.0, 0.0, 0.0, 0.0];
                    push_static(comp.id, format!("{name} (pinion)"), mesh_a, [off_a, 0.0, cursor_z], id_q, [168, 178, 192], 0.0, visuals, bodies);
                    push_static(
                        comp.id,
                        format!("{name} ({})", if is_internal { "ring" } else { "wheel" }),
                        mesh_b,
                        [off_b, 0.0, cursor_z],
                        id_q,
                        [138, 152, 170],
                        0.0,
                        visuals,
                        bodies,
                    );
                    cursor_z += fw * 1.8 + 0.02;
                }
            }
            "elastic_gear" => {
                let Ok(eg) = params::ElasticGearParams::try_read(&p) else { continue };
                if !should_emit_0d_gear_preview(&eg.show_3d_preview, has_3d_parts) {
                    continue;
                }
                let legacy = gear_uses_legacy_sizing(comp, "Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"]);
                let tf_cyl = gear_effective_tooth_form(comp, eg.helix_angle_deg);
                let helix_deg = if tf_cyl == ToothForm::Spur { 0.0 } else { eg.helix_angle_deg.clamp(-45.0, 45.0) };
                let alpha_deg = eg.pressure_angle_deg.clamp(10.0, 35.0);
                let tip_b = if comp.params.contains_key("tip_relief_b_um") { eg.tip_relief_b_um } else { eg.tip_relief_um };
                let micro = build_micro_geometry(
                    crate::gears::nvh::gear_microgeometry_enabled(comp),
                    eg.tip_relief_um,
                    tip_b,
                    eg.tip_relief_len_frac,
                    eg.tip_relief_exp,
                    eg.root_relief_um,
                    eg.root_relief_b_um,
                    eg.profile_crowning_um,
                    eg.lead_crowning_um,
                    eg.end_relief_um,
                    eg.helix_slope_um,
                    eg.misalignment_mrad,
                    eg.backlash_mm,
                    eg.tip_chamfer_mm,
                    eg.edge_chamfer_mm,
                );
                let (z1, z2, mn, fw) = if legacy {
                    let za_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", eg.teeth_a);
                    let zb_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_b", eg.teeth_b);
                    let [ra, rb] = crate::mechviz::teeth::pair_radii(eg.ra, eg.rb, za_in, zb_in).unwrap_or([0.05, 0.10]);
                    let [z1, z2] = crate::mechviz::teeth::draw_counts(ra, rb, za_in, zb_in);
                    let mn = if comp.params.contains_key("module_mm") && eg.module_mm > 0.0 {
                        (eg.module_mm * 1e-3).clamp(0.0003, 0.1)
                    } else {
                        (2.0 * ra * helix_deg.to_radians().cos() / (z1 as f64)).clamp(0.0003, 0.1)
                    };
                    let fw = if comp.params.contains_key("face_width_mm") && eg.face_width_mm > 0.0 {
                        (eg.face_width_mm * 1e-3).max(0.002)
                    } else {
                        (10.0 * mn).clamp(0.010, 0.12)
                    };
                    (z1, z2, mn, fw)
                } else {
                    (
                        eg.teeth_a.max(6) as u32,
                        eg.teeth_b.max(6) as u32,
                        (eg.module_mm * 1e-3).max(1e-4),
                        (eg.face_width_mm * 1e-3).max(0.002),
                    )
                };
                if let Some(((mesh_a, off_a), (mesh_b, off_b))) = build_cylindrical_preview_meshes(
                    z1,
                    z2,
                    mn,
                    alpha_deg,
                    helix_deg,
                    fw,
                    eg.profile_shift_a,
                    eg.profile_shift_b,
                    eg.ha_star,
                    eg.hf_star,
                    eg.rho_fp_star,
                    eg.internal,
                    tf_cyl,
                    micro,
                    0.25,
                ) {
                    let id_q = [1.0, 0.0, 0.0, 0.0];
                    push_static(comp.id, format!("{name} (pinion)"), mesh_a, [off_a, 0.0, cursor_z], id_q, [168, 178, 192], 0.0, visuals, bodies);
                    push_static(
                        comp.id,
                        format!("{name} ({})", if eg.internal { "ring" } else { "wheel" }),
                        mesh_b,
                        [off_b, 0.0, cursor_z],
                        id_q,
                        [138, 152, 170],
                        0.0,
                        visuals,
                        bodies,
                    );
                    cursor_z += fw * 1.8 + 0.02;
                }
            }
            "gearbox" => {
                let Ok(gp) = params::GearboxParams::try_read(&p) else { continue };
                if !should_emit_0d_gear_preview(&gp.show_3d_preview, has_3d_parts) {
                    continue;
                }
                let is_angled = gp.gearbox_type.starts_with("Angled");
                let ratio = if gear_uses_legacy_sizing(comp, "Ratio", &["ratio"], &["teeth_in", "teeth_out"]) {
                    let zi = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_in", gp.teeth_in);
                    let zo = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_out", gp.teeth_out);
                    crate::mechviz::teeth::speed_ratio(gp.ratio, zi, zo).unwrap_or(0.5)
                } else if gp.teeth_in > 0 && gp.teeth_out > 0 {
                    (if gp.internal { 1.0 } else { -1.0 }) * (gp.teeth_in as f64) / (gp.teeth_out as f64)
                } else {
                    -0.5
                };
                let (z1, z2, mn, fw, is_internal, tf_cyl, alpha_deg, helix_deg, micro) =
                    resolve_gearbox_preview_spec(comp, &gp, ratio, is_angled);
                if is_angled {
                    let apex = [0.0, 0.0, cursor_z];
                    if let Some(((mesh_a, pos_a, rot_a), (mesh_b, pos_b, rot_b))) = build_bevel_preview_meshes(
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        helix_deg,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        micro,
                        0.25,
                        gp.dir1,
                        gp.dir2,
                    ) {
                        push_static(comp.id, format!("{name} (pinion)"), mesh_a, add(apex, pos_a), rot_a, [168, 178, 192], 0.0, visuals, bodies);
                        push_static(comp.id, format!("{name} (wheel)"), mesh_b, add(apex, pos_b), rot_b, [138, 152, 170], 0.0, visuals, bodies);
                        cursor_z += (z1.max(z2) as f64) * mn + 0.03;
                    }
                } else {
                    let w = unit3(gp.dir);
                    let (u, v) = ortho_plane_from_centers(w, [0.0; 3], [1.0, 0.0, 0.0]);
                    let rot = basis_to_quat(u, v, w);
                    let origin = [0.0, 0.0, cursor_z];
                    if let Some(((mesh_a, off_a), (mesh_b, off_b))) = build_cylindrical_preview_meshes(
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        helix_deg,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        gp.rho_fp_star,
                        is_internal,
                        tf_cyl,
                        micro,
                        0.25,
                    ) {
                        push_static(comp.id, format!("{name} (pinion)"), mesh_a, add(origin, scale(u, off_a)), rot, [168, 178, 192], 0.0, visuals, bodies);
                        push_static(
                            comp.id,
                            format!("{name} ({})", if is_internal { "ring" } else { "wheel" }),
                            mesh_b,
                            add(origin, scale(u, off_b)),
                            rot,
                            [138, 152, 170],
                            0.0,
                            visuals,
                            bodies,
                        );
                        cursor_z += fw * 1.8 + 0.02;
                    }
                }
            }
            "planetary" => {
                let Ok(pp) = params::PlanetaryParams::try_read(&p) else { continue };
                if !should_emit_0d_gear_preview(&pp.show_3d_preview, has_3d_parts) {
                    continue;
                }
                let t0 = if gear_uses_legacy_sizing(comp, "Ordinary ratio t0", &["t0"], &["teeth_sun", "teeth_ring"]) {
                    let zs = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_sun", pp.teeth_sun);
                    let zr = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_ring", pp.teeth_ring);
                    crate::mechviz::teeth::willis_t0(pp.t0, zs, zr).unwrap_or(-2.5)
                } else if pp.teeth_sun > 0 && pp.teeth_ring > 0 {
                    -(pp.teeth_ring as f64) / (pp.teeth_sun as f64)
                } else {
                    -2.5
                };
                let (z_s, z_p, z_r, n_planets, mn, fw, tf_cyl, alpha_deg, helix_deg, micro) =
                    resolve_planetary_preview_spec(comp, &pp, t0);
                if let Some(set) = build_planetary_preview_meshes(
                    z_s,
                    z_p,
                    z_r,
                    n_planets,
                    mn,
                    alpha_deg,
                    helix_deg,
                    fw,
                    pp.profile_shift_a,
                    pp.profile_shift_b,
                    pp.profile_shift_ring,
                    pp.ha_star,
                    pp.hf_star,
                    pp.rho_fp_star,
                    tf_cyl,
                    micro,
                ) {
                    let origin = [0.0, 0.0, cursor_z];
                    let id_q = [1.0, 0.0, 0.0, 0.0];
                    push_static(comp.id, format!("{name} (sun)"), set.sun, origin, id_q, [182, 174, 152], 0.0, visuals, bodies);
                    for (idx, (mesh_p, theta0)) in set.planets.into_iter().enumerate() {
                        let (sa, ca) = theta0.sin_cos();
                        let pos_p = [set.orbit_radius * ca, set.orbit_radius * sa, cursor_z];
                        let (hs, hc) = (0.5 * theta0).sin_cos();
                        let rot_p = [hc, 0.0, 0.0, hs];
                        push_static(comp.id, format!("{name} (planet {})", idx + 1), mesh_p, pos_p, rot_p, [156, 170, 188], 0.0, visuals, bodies);
                    }
                    push_static(comp.id, format!("{name} (ring)"), set.ring, origin, id_q, [124, 138, 156], 0.0, visuals, bodies);
                    cursor_z += fw * 1.8 + 0.02;
                }
            }
            "gear_3d" => {
                let Ok(gp) = params::Gear3dParams::try_read(&p) else { continue };
                if !gp.show_3d_gears {
                    continue;
                }
                let legacy = gear_uses_legacy_sizing(comp, "Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"]);
                let is_bevel = !legacy && gp.tooth_form == "Bevel";
                let epicyclic = !is_bevel && gp.epicyclic;
                let tf_cyl = gear_effective_tooth_form(comp, gp.beta);
                let beta_eff = if is_bevel {
                    gp.beta.clamp(-45.0, 45.0)
                } else if tf_cyl == ToothForm::Spur {
                    0.0
                } else {
                    gp.beta.clamp(-45.0, 45.0)
                };
                let alpha_deg = gp.alpha.clamp(10.0, 35.0);
                let tip_b = if comp.params.contains_key("tip_relief_b_um") { gp.tip_relief_b_um } else { gp.tip_relief_um };
                let micro = build_micro_geometry(
                    crate::gears::nvh::gear_microgeometry_enabled(comp),
                    gp.tip_relief_um,
                    tip_b,
                    gp.tip_relief_len_frac,
                    gp.tip_relief_exp,
                    gp.root_relief_um,
                    gp.root_relief_b_um,
                    gp.profile_crowning_um,
                    gp.lead_crowning_um,
                    gp.end_relief_um,
                    gp.helix_slope_um,
                    gp.misalignment_mrad,
                    gp.backlash_mm,
                    gp.tip_chamfer_mm,
                    gp.edge_chamfer_mm,
                );
                let (z1, z2, mn, fw) = if legacy {
                    let za_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", gp.teeth_a);
                    let zb_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_b", gp.teeth_b);
                    let [ra, rb] = crate::mechviz::teeth::pair_radii(gp.ra, gp.rb, za_in, zb_in).unwrap_or([0.1, 0.2]);
                    let [z1, z2] = crate::mechviz::teeth::draw_counts(ra, rb, za_in, zb_in);
                    let mn = (2.0 * ra * beta_eff.to_radians().cos() / (z1 as f64)).clamp(0.0003, 0.1);
                    let fw = if comp.params.contains_key("face_width_mm") && gp.face_width_mm > 0.0 {
                        (gp.face_width_mm * 1e-3).max(0.002)
                    } else {
                        (10.0 * mn).clamp(0.008, 0.25)
                    };
                    (z1, z2, mn, fw)
                } else {
                    (
                        gp.teeth_a.max(6) as u32,
                        gp.teeth_b.max(6) as u32,
                        (gp.module_mm * 1e-3).max(1e-4),
                        (gp.face_width_mm * 1e-3).max(0.002),
                    )
                };
                if is_bevel {
                    let apex = [0.0, 0.0, cursor_z];
                    if let Some(((mesh_a, pos_a, rot_a), (mesh_b, pos_b, rot_b))) = build_bevel_preview_meshes(
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        beta_eff,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        micro,
                        gp.bore_ratio,
                        gp.axis,
                        gp.axis_b,
                    ) {
                        push_static(comp.id, format!("{name} (A)"), mesh_a, add(apex, pos_a), rot_a, [168, 178, 192], 0.0, visuals, bodies);
                        push_static(comp.id, format!("{name} (B)"), mesh_b, add(apex, pos_b), rot_b, [138, 152, 170], 0.0, visuals, bodies);
                        cursor_z += (z1.max(z2) as f64) * mn + 0.03;
                    }
                } else {
                    let w = unit3(gp.axis);
                    let (u, v) = ortho_plane_from_centers(w, [0.0; 3], [1.0, 0.0, 0.0]);
                    let rot = basis_to_quat(u, v, w);
                    let origin = if gp.shafts == "Absolute points" { gp.pos_a } else { [0.0, 0.0, cursor_z] };
                    if let Some(((mesh_a, off_a), (mesh_b, off_b))) = build_cylindrical_preview_meshes(
                        z1,
                        z2,
                        mn,
                        alpha_deg,
                        beta_eff,
                        fw,
                        gp.profile_shift_a,
                        gp.profile_shift_b,
                        gp.ha_star,
                        gp.hf_star,
                        gp.rho_fp_star,
                        epicyclic,
                        tf_cyl,
                        micro,
                        gp.bore_ratio,
                    ) {
                        push_static(comp.id, format!("{name} (A)"), mesh_a, add(origin, scale(u, off_a)), rot, [168, 178, 192], 0.0, visuals, bodies);
                        push_static(comp.id, format!("{name} (B)"), mesh_b, add(origin, scale(u, off_b)), rot, [138, 152, 170], 0.0, visuals, bodies);
                        cursor_z += fw * 1.8 + 0.02;
                    }
                }
            }
            "rack_pinion" => {
                let Ok(rp) = params::RackPinionParams::try_read(&p) else { continue };
                if !rp.show_3d_gears {
                    continue;
                }
                let legacy = gear_uses_legacy_sizing(comp, "Pitch radius", &["radius"], &["teeth_a"]);
                let alpha_deg = rp.alpha.clamp(10.0, 35.0);
                let beta_deg = rp.helix_angle_deg.clamp(-45.0, 45.0);
                let beta_rad = beta_deg.to_radians();
                let cos_b = beta_rad.cos().max(1e-3);
                let (r_pinion, z_pin, mn) = if legacy {
                    let r = rp.radius.max(1e-4);
                    let z_in = crate::mechviz::teeth::legacy_explicit_teeth(comp, "teeth_a", rp.teeth_a);
                    let z = if z_in >= 6 { z_in as u32 } else { 20 };
                    let mn = (2.0 * r * cos_b / (z as f64)).max(1e-4);
                    (r, z, mn)
                } else {
                    let mn = (rp.module_mm * 1e-3).max(1e-4);
                    let z = rp.teeth_a.max(6) as u32;
                    let r = 0.5 * (z as f64) * (mn / cos_b);
                    (r, z, mn)
                };
                let fw = if comp.params.contains_key("face_width_mm") && rp.face_width_mm > 0.0 {
                    (rp.face_width_mm * 1e-3).max(0.002)
                } else if !legacy {
                    (rp.face_width_mm * 1e-3).max(0.002)
                } else {
                    (10.0 * mn).clamp(0.010, 0.12)
                };
                let mt = mn / cos_b;
                let pt = std::f64::consts::PI * mt;
                let rack_len = rp.rack_length.max(2.0 * pt);
                let n_rack_teeth = ((rack_len / pt).round() as u32).clamp(4, 240);
                let rack_len_exact = (n_rack_teeth as f64) * pt;
                let delta_u = (0.5 * rack_len_exact).rem_euclid(pt);
                let pinion_phase = -delta_u / r_pinion.max(1e-9);
                let micro = build_micro_geometry(
                    crate::gears::nvh::gear_microgeometry_enabled(comp),
                    rp.tip_relief_um,
                    rp.tip_relief_b_um,
                    rp.tip_relief_len_frac,
                    rp.tip_relief_exp,
                    rp.root_relief_um,
                    rp.root_relief_b_um,
                    rp.profile_crowning_um,
                    rp.lead_crowning_um,
                    rp.end_relief_um,
                    rp.helix_slope_um,
                    rp.misalignment_mrad,
                    rp.backlash_mm,
                    rp.tip_chamfer_mm,
                    rp.edge_chamfer_mm,
                );
                let zp = unit3(rp.pinion_axis);
                let xr_raw = sub(rp.rack_dir, scale(zp, dot3(rp.rack_dir, zp)));
                let xr = if norm(xr_raw) > 1e-9 {
                    scale(xr_raw, 1.0 / norm(xr_raw))
                } else {
                    ortho_plane_from_centers(zp, [0.0; 3], [1.0, 0.0, 0.0]).0
                };
                let n_rack = cross(zp, xr);
                let v_rack = scale(n_rack, -1.0);
                let u_rack = cross(v_rack, zp);
                let pin_pos = if norm(rp.pinion_pos) > 1e-12 { rp.pinion_pos } else { [0.0, 0.0, cursor_z] };
                let contact_pos = add(pin_pos, scale(n_rack, r_pinion));
                let r_root = (r_pinion - (rp.hf_star - rp.profile_shift_a) * mn).max(0.0);
                let pin_spec = GearSolidSpec {
                    z: z_pin,
                    module_n_m: mn,
                    pressure_angle_n_rad: alpha_deg.to_radians(),
                    helix_angle_rad: beta_rad,
                    herringbone: false,
                    is_internal: false,
                    face_width_m: fw,
                    profile_shift: rp.profile_shift_a,
                    ha_star: rp.ha_star,
                    hf_star: rp.hf_star,
                    rho_fp_star: rp.rho_fp_star,
                    backlash_m: 0.5 * micro.backlash_m,
                    tip_relief_m: micro.tip_relief_pinion_m,
                    tip_relief_length_frac: micro.tip_relief_length_frac,
                    tip_relief_exponent: micro.tip_relief_exponent,
                    root_relief_m: micro.root_relief_pinion_m,
                    profile_crowning_m: micro.profile_crowning_m,
                    lead_crowning_m: micro.lead_crowning_m,
                    end_relief_m: micro.end_relief_m,
                    helix_slope_mod_m: micro.helix_slope_mod_m,
                    tip_chamfer_m: micro.tip_chamfer_m,
                    edge_chamfer_m: micro.edge_chamfer_m,
                    bore_radius_m: 0.25 * r_root.min(r_pinion),
                    phase_rad: pinion_phase,
                    ..Default::default()
                };
                let rack_spec = RackSolidSpec {
                    module_n_m: mn,
                    pressure_angle_n_rad: alpha_deg.to_radians(),
                    helix_angle_rad: beta_rad,
                    n_teeth: n_rack_teeth,
                    face_width_m: fw,
                    backing_height_m: (2.2 * mn).max(0.005),
                    ha_star: rp.ha_star,
                    hf_star: rp.hf_star,
                    backlash_m: 0.5 * micro.backlash_m,
                    tip_relief_m: micro.tip_relief_wheel_m,
                    lead_crowning_m: micro.lead_crowning_m,
                    edge_chamfer_m: micro.edge_chamfer_m,
                };
                if let Ok(mesh_pin) = build_gear_mesh(&pin_spec) {
                    let rot_pin = basis_to_quat(n_rack, u_rack, zp);
                    push_static(comp.id, format!("{name} (pinion)"), mesh_pin, pin_pos, rot_pin, [168, 178, 192], 0.0, visuals, bodies);
                }
                if let Ok(mesh_rack) = build_rack_mesh(&rack_spec) {
                    let rot_rack = basis_to_quat(u_rack, v_rack, zp);
                    let half_len = 0.5 * rack_len_exact;
                    push_static(comp.id, format!("{name} (rack)"), mesh_rack, contact_pos, rot_rack, [138, 152, 170], half_len, visuals, bodies);
                }
                cursor_z += fw * 1.8 + 0.02;
            }
            _ => {}
        }
    }

    if lo[0].is_finite() {
        *size = (*size).max(norm(sub(hi, lo))).max(2.0 * max_r);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_micro_geometry(
    enabled: bool,
    tip_relief_um: f64,
    tip_relief_b_um: f64,
    tip_relief_len_frac: f64,
    tip_relief_exp: f64,
    root_relief_um: f64,
    root_relief_b_um: f64,
    profile_crowning_um: f64,
    lead_crowning_um: f64,
    end_relief_um: f64,
    helix_slope_um: f64,
    misalignment_mrad: f64,
    backlash_mm: f64,
    tip_chamfer_mm: f64,
    edge_chamfer_mm: f64,
) -> crate::gears::involute::MicroGeometry {
    if !enabled {
        return crate::gears::involute::MicroGeometry {
            backlash_m: backlash_mm.max(0.0) * 1e-3,
            ..crate::gears::involute::MicroGeometry::ideal()
        };
    }
    crate::gears::involute::MicroGeometry {
        tip_relief_pinion_m: tip_relief_um.max(0.0) * 1e-6,
        tip_relief_wheel_m: tip_relief_b_um.max(0.0) * 1e-6,
        tip_relief_length_frac: tip_relief_len_frac,
        tip_relief_exponent: tip_relief_exp,
        root_relief_pinion_m: root_relief_um.max(0.0) * 1e-6,
        root_relief_wheel_m: root_relief_b_um.max(0.0) * 1e-6,
        profile_crowning_m: profile_crowning_um.max(0.0) * 1e-6,
        lead_crowning_m: lead_crowning_um.max(0.0) * 1e-6,
        end_relief_m: end_relief_um.max(0.0) * 1e-6,
        helix_slope_mod_m: helix_slope_um * 1e-6,
        misalignment_rad: misalignment_mrad * 1e-3,
        backlash_m: backlash_mm.max(0.0) * 1e-3,
        tip_chamfer_m: tip_chamfer_mm.max(0.0) * 1e-3,
        edge_chamfer_m: edge_chamfer_mm.max(0.0) * 1e-3,
    }
}

/// Builds an [`InvoluteGearPair`] from cylindrical gear parameters. For internal pairs where
/// `z1 > z2` (ring wired to A, pinion wired to B), swaps pinion/ring roles and returns
/// `(Some(pair), true)`.
#[allow(clippy::too_many_arguments)]
fn build_cylindrical_pair(
    z1: u32,
    z2: u32,
    mn: f64,
    alpha_n_deg: f64,
    beta_deg: f64,
    face_width_m: f64,
    x1: f64,
    x2: f64,
    ha_star: f64,
    hf_star: f64,
    rho_fp_star: f64,
    is_internal: bool,
    tooth_form: crate::gears::involute::ToothForm,
    mat: crate::gears::involute::GearMaterial,
    mut micro: crate::gears::involute::MicroGeometry,
) -> (Option<crate::gears::involute::InvoluteGearPair>, bool) {
    use crate::gears::involute::{InvoluteGearPair, ToothForm};

    if !(mn > 0.0 && face_width_m > 0.0) {
        return (None, false);
    }
    let swapped = is_internal && z1 > z2;
    let (za, zb, xa, xb) = if swapped {
        std::mem::swap(&mut micro.tip_relief_pinion_m, &mut micro.tip_relief_wheel_m);
        std::mem::swap(&mut micro.root_relief_pinion_m, &mut micro.root_relief_wheel_m);
        (z2, z1, x2, x1)
    } else {
        (z1, z2, x1, x2)
    };
    if is_internal && (za < 6 || zb < 12 || zb <= za) {
        return (None, swapped);
    }
    if !is_internal && (za < 6 || zb < 6) {
        return (None, false);
    }
    let mut pair = if is_internal {
        let mut g = InvoluteGearPair::internal(za, zb, mn, beta_deg, face_width_m);
        g.tooth_form = tooth_form;
        if tooth_form != ToothForm::Spur {
            g.helix_angle_rad = beta_deg.to_radians();
        }
        g
    } else {
        match tooth_form {
            ToothForm::Spur => InvoluteGearPair::spur(za, zb, mn, face_width_m),
            ToothForm::Helical => InvoluteGearPair::helical(za, zb, mn, beta_deg, face_width_m),
            ToothForm::Herringbone => InvoluteGearPair::herringbone(za, zb, mn, beta_deg, face_width_m),
        }
    };
    pair.pressure_angle_n_rad = alpha_n_deg.clamp(10.0, 35.0).to_radians();
    pair.x1 = xa;
    pair.x2 = xb;
    if ha_star > 0.2 {
        pair.ha_star = ha_star;
    }
    if hf_star > 0.2 {
        pair.hf_star = hf_star;
    }
    if rho_fp_star > 0.0 {
        pair.rho_fp_star = rho_fp_star;
    }
    pair.mat1 = mat;
    pair.mat2 = mat;
    pair.micro = micro;
    (Some(pair), swapped)
}

fn compute_tvms_harmonics(
    mesh: &crate::gears::involute::MeshCycleResult,
    r_pinion: f64,
    k_target: f64,
) -> Option<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    if !(mesh.mean_stiffness_n_per_m > 0.0 && r_pinion > 0.0 && !mesh.stiffness_n_per_m.is_empty()) {
        return None;
    }
    let n_samp = mesh.stiffness_n_per_m.len();
    let k_scale = k_target / mesh.mean_stiffness_n_per_m;
    let ste_mean = mesh.ste_m.iter().copied().sum::<f64>() / (n_samp as f64);
    let mut ak = [0.0_f64; 3];
    let mut bk = [0.0_f64; 3];
    let mut ae = [0.0_f64; 3];
    let mut be = [0.0_f64; 3];
    for h in 0..3 {
        let mut csk = 0.0;
        let mut snk = 0.0;
        let mut cse = 0.0;
        let mut sne = 0.0;
        for (&phi, (&kv, &ev)) in mesh
            .phase_frac
            .iter()
            .zip(mesh.stiffness_n_per_m.iter().zip(mesh.ste_m.iter()))
        {
            let ang = 2.0 * std::f64::consts::PI * ((h + 1) as f64) * phi;
            let (sa, ca) = ang.sin_cos();
            let dk = (kv - mesh.mean_stiffness_n_per_m) * k_scale;
            let de = (ev - ste_mean) / r_pinion;
            csk += dk * ca;
            snk += dk * sa;
            cse += de * ca;
            sne += de * sa;
        }
        let scale_f = 2.0 / (n_samp as f64);
        ak[h] = csk * scale_f;
        bk[h] = snk * scale_f;
        ae[h] = cse * scale_f;
        be[h] = sne * scale_f;
    }
    Some((ak, bk, ae, be))
}

/// Distance from point `x` to triangle `t`.
fn point_tri_dist(x: [f64; 3], t: &[[f64; 3]; 3]) -> f64 {
    point_tri_closest(x, t).0
}

/// Distance of `x` to the triangle `t` and the barycentric weights (of the vertices `t[0..3]`, summing to 1) of the
/// closest point on the triangle.
fn point_tri_closest(x: [f64; 3], t: &[[f64; 3]; 3]) -> (f64, [f64; 3]) {
    let (a, b, c) = (t[0], t[1], t[2]);
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(x, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    let (d00, d01, d11) = (dot3(ab, ab), dot3(ab, ac), dot3(ac, ac));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-30 {
        return (norm(ap), [1.0, 0.0, 0.0]);
    }
    // barycentric coordinates of the projection, clamped to the triangle
    let mut v = (d11 * d1 - d01 * d2) / den;
    let mut w = (d00 * d2 - d01 * d1) / den;
    v = v.clamp(0.0, 1.0);
    w = w.clamp(0.0, 1.0 - v);
    let q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w];
    (norm(sub(x, q)), [1.0 - v - w, v, w])
}

/// Ties every node of the multiphysics solid set `ns` (slave) to the nearest triangle of the surface facets of the
/// multiphysics solid set `faces` (master): the slave displacement equals the barycentric combination of the three
/// master nodal displacements, `u_s = Σ w_k u_mk` (`w_k` of the closest point of the triangle, clamped to it, `Σ w_k = 1`).
/// Quadrilateral facets are split into two triangles along the first diagonal. Nodes farther than `gap` [m] from the
/// master surface stay free. When both sets belong to the same solid, triangles that contain the node are skipped.
/// Returns the number of tied nodes.
fn mp_node_face_tie(cx: &mut Ctx, ns: &NodeSet, faces: &NodeSet, gap: f64) -> Result<usize, String> {
    let (Some(slave), Some(master)) = (ns.mp, faces.mp) else {
        return Err("node-to-face tie of multiphysics solids needs two multiphysics parts".into());
    };
    // positions of the master nodes (reference configuration), looked up by local node id of the master solid
    let at: std::collections::HashMap<i32, [f64; 3]> =
        faces.nodes.iter().copied().zip(faces.pos.iter().copied()).collect();
    let mut tris: Vec<[i32; 3]> = vec![];
    let mut tri_pos: Vec<[[f64; 3]; 3]> = vec![];
    for (f, _) in &faces.facets {
        // linear corners come first: 3 (triangle) or 4 (quadrilateral); mid-edge nodes of higher-order facets follow
        let corners: &[[usize; 3]] = match f.len() {
            3 | 6 => &[[0, 1, 2]],
            4 | 8 => &[[0, 1, 2], [0, 2, 3]],
            _ => &[],
        };
        for c in corners {
            let t = [f[c[0]], f[c[1]], f[c[2]]];
            if let (Some(a), Some(b), Some(d)) = (at.get(&t[0]), at.get(&t[1]), at.get(&t[2])) {
                tris.push(t);
                tri_pos.push([*a, *b, *d]);
            }
        }
    }
    if tris.is_empty() {
        return Err("the 'faces' connection area has no usable surface facets".into());
    }
    let same_solid = slave == master;
    let mut tied = 0;
    for (&n, &x) in ns.nodes.iter().zip(&ns.pos) {
        let best = tri_pos
            .iter()
            .enumerate()
            .filter(|(i, _)| !same_solid || !tris[*i].contains(&n))
            .map(|(i, t)| (i, point_tri_closest(x, t)))
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0));
        let Some((i, (d, mut w))) = best else { continue };
        if d > gap {
            continue;
        }
        // snap the weights of coincident nodes (1, 0, 0) and renormalize, so no near-zero terms enter the constraint
        for wk in w.iter_mut() {
            if wk.abs() < 1e-9 {
                *wk = 0.0;
            }
        }
        let sum: f64 = w.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        w = w.map(|v| v / sum);
        cx.sim.mp_tie_node_face(slave, n, master, &tris[i], &w)?;
        tied += 1;
    }
    if tied == 0 {
        return Err(format!("no node is within {gap} m of the other surface"));
    }
    Ok(tied)
}

// ----------------------------------------------------------------- Mechanical friction / loss -> heat coupling

/// Returns `true` when component `comp` has a connection on its `heat` interface.
fn mech_heat_wired(project: &Project, comp: u32) -> bool {
    project
        .connections
        .iter()
        .any(|x| (x.a.comp == comp && x.a.interface == "heat") || (x.b.comp == comp && x.b.interface == "heat"))
}

/// Mechanical loss / thermal-feedback entry attached to a connector component (`clutch`, `brake`,
/// `joint_brake`, `bearing_journal`, `bearing_rolling`, `tsda`, `rsda`, `gear`, `gearbox`,
/// `planetary`, `torque_converter`).
///
/// Governing equations (SI units):
/// - Clutch / brake / joint_brake:
///   $P_{\text{loss}} = |T_{\text{trans}} \cdot \omega_{\text{slip}}|$,
///   thermal fade factor $\mu(T)/\mu_0 = \operatorname{clamp}(1 + \alpha_{\text{fade}} (T - T_{\text{ref}}), \mu_{\min}, 2)$.
/// - Bearings (`bearing_journal`, `bearing_rolling`):
///   $P_{\text{loss}} = T_f |\omega|$, oil viscosity $\mu(T) = \mu_0 \exp(\beta (1/T - 1/T_{\text{ref}}))$.
/// - Dampers (`tsda`, `rsda`):
///   $c(T) = c_0 \exp(\alpha_c (T - T_{\text{ref}}))$, $P_{\text{loss}} = c(T) \dot{q}^2$.
/// - Gears (`gear`, `gearbox`):
///   $P_{\text{loss}} = (1 - \eta) |T_{\text{in}} \omega_{\text{in}}|$,
///   drag torque $\tau_{\text{drag}} = -\tanh(\omega_{\text{in}} / 10^{-3}) (1 - \eta) |T_{\text{in}}|$.
/// - Planetary (`planetary`):
///   carrier-frame rolling mesh power $P_{\text{mesh}} = |T_{\text{sun}} (\omega_{\text{sun}} - \omega_{\text{carrier}})|$,
///   internal drag torque between sun and carrier $\tau_{\text{drag}} = -\tanh((\omega_s - \omega_c)/10^{-3})(1 - \eta)|T_{\text{sun}}|$,
///   conserving external angular momentum.
/// - Torque converter (`torque_converter`):
///   hydrodynamic slip dissipation $P_{\text{hydro}} = \max(0, -T_{\text{in}}(\omega_i - \omega_{\text{st}}) - T_{\text{out}}(\omega_t - \omega_{\text{st}}))$
///   plus optional oil-viscosity-scaled churning drag $c_{\text{visc}} \mu_{\text{rel}}(T) (\omega_i - \omega_t)^2$.
#[derive(Clone, Debug)]
pub struct MechHeatEntry {
    pub comp_id: u32,
    pub kind: MechHeatKind,
    /// Attached `ThermalNet` external exchange index (`None` when `heat` interface is unwired).
    pub ext_idx: Option<usize>,
    /// Current coupled thermal-node temperature [K] (293.15 K default).
    pub temp_k: f64,
    /// Last computed mechanical loss power [W].
    pub last_power_w: f64,
}

impl MechHeatEntry {
    pub fn new(comp_id: u32, kind: MechHeatKind) -> Self {
        Self { comp_id, kind, ext_idx: None, temp_k: 293.15, last_power_w: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub enum MechHeatKind {
    ClutchBrake {
        item_id: i32,
        fn_live_id: Option<i32>,
        base_mod: FnSpec,
        fade_tc: f64,
        fade_t_ref: f64,
        fade_min: f64,
    },
    JointBrake {
        item_id: i32,
        ia: i32,
        ib: i32,
        axis_local_b: [f64; 3],
        fn_live_id: Option<i32>,
        base_mod: FnSpec,
        fade_tc: f64,
        fade_t_ref: f64,
        fade_min: f64,
    },
    Bearing {
        item_id: i32,
        power_idx: usize,
        temp_atomic: Arc<AtomicU64>,
    },
    SpringDamper {
        item_id: i32,
        c0: f64,
        c_temp_tc: f64,
        c_t_ref: f64,
        fn_live_id: Option<i32>,
        base_act: FnSpec,
    },
    Gear {
        item_id: i32,
        s_in: i32,
        eta: f64,
        drag_item: Option<i32>,
    },
    Planetary {
        item_id: i32,
        s_carrier: i32,
        s_sun: i32,
        eta: f64,
        drag_item: Option<i32>,
    },
    TorqueConverter {
        item_id: i32,
        s_imp: i32,
        s_turb: i32,
        s_stator: i32,
        visc_drag: f64,
        visc_beta: f64,
        visc_t_ref: f64,
        drag_item: Option<i32>,
    },
}

/// Attaches all mechanical components with wired `heat` interfaces to `ThermalNet` external exchanges
/// and initializes their temperatures from the thermal nodes.
pub fn mech_heat_attach(entries: &mut [MechHeatEntry], th: &mut crate::thermal_net::Runtime) -> Result<(), String> {
    for e in entries.iter_mut() {
        e.ext_idx = th.ext_attach(e.comp_id, "heat")?;
        if let Some(ei) = e.ext_idx {
            let t0 = th.ext_temp(ei);
            e.temp_k = t0;
            if let MechHeatKind::Bearing { temp_atomic, .. } = &e.kind {
                temp_atomic.store(t0.to_bits(), Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

/// Returns `true` if any mechanical heat entry is wired to a thermal network node.
#[inline]
pub fn mech_heat_has_thermal(entries: &[MechHeatEntry]) -> bool {
    entries.iter().any(|e| e.ext_idx.is_some())
}

/// Applies temperature-dependent friction fade, oil viscosity, damper `c(T)`, and gear mesh drag
/// torques to Chrono before stepping `[t, t + dt]`.
pub fn mech_heat_before(entries: &mut [MechHeatEntry], sim: &mut Sim, t: f64) {
    for e in entries.iter_mut() {
        match &e.kind {
            MechHeatKind::ClutchBrake { fn_live_id, base_mod, fade_tc, fade_t_ref, fade_min, .. }
            | MechHeatKind::JointBrake { fn_live_id, base_mod, fade_tc, fade_t_ref, fade_min, .. } => {
                if *fade_tc != 0.0
                    && let Some(fid) = *fn_live_id
                {
                    let fac = (1.0 + fade_tc * (e.temp_k - fade_t_ref)).clamp(*fade_min, 2.0);
                    let m = (base_mod.eval(t) * fac).clamp(0.0, 2.0);
                    sim.function_set_override(fid, true, m, 0.0);
                }
            }
            MechHeatKind::SpringDamper { item_id, c0, c_temp_tc, c_t_ref, fn_live_id, base_act } => {
                if *c_temp_tc != 0.0
                    && let Some(fid) = *fn_live_id
                {
                    let c_eff = c0 * (c_temp_tc * (e.temp_k - c_t_ref)).exp().clamp(0.05, 20.0);
                    let rate = sim.item_get(*item_id).get(1).copied().unwrap_or(0.0);
                    let f_act = base_act.eval(t) - (c_eff - c0) * rate;
                    sim.function_set_override(fid, true, f_act, 0.0);
                }
            }
            MechHeatKind::Gear { item_id, s_in, eta, drag_item } => {
                if *eta < 1.0
                    && let Some(did) = *drag_item
                {
                    let t_in = sim.item_get(*item_id).first().copied().unwrap_or(0.0);
                    let w_in = sim.shaft_get(*s_in)[1];
                    let tau_drag = -(w_in / 1e-3).tanh() * (1.0 - eta) * t_in.abs();
                    sim.shaft_torque_set(did, tau_drag);
                }
            }
            MechHeatKind::Planetary { item_id, s_carrier, s_sun, eta, drag_item } => {
                if *eta < 1.0
                    && let Some(did) = *drag_item
                {
                    let t_sun = sim.item_get(*item_id).get(2).copied().unwrap_or(0.0);
                    let w_rel = sim.shaft_get(*s_sun)[1] - sim.shaft_get(*s_carrier)[1];
                    let tau_drag = -(w_rel / 1e-3).tanh() * (1.0 - eta) * t_sun.abs();
                    sim.shaft_torque_set(did, tau_drag);
                }
            }
            MechHeatKind::TorqueConverter { s_imp, s_turb, visc_drag, visc_beta, visc_t_ref, drag_item, .. } => {
                if *visc_drag > 0.0
                    && let Some(did) = *drag_item
                {
                    let mu_rel = if *visc_beta != 0.0 {
                        (visc_beta * (1.0 / e.temp_k.max(1.0) - 1.0 / visc_t_ref.max(1.0))).exp().clamp(0.1, 10.0)
                    } else {
                        1.0
                    };
                    let w_slip = sim.shaft_get(*s_imp)[1] - sim.shaft_get(*s_turb)[1];
                    sim.shaft_torque_set(did, -visc_drag * mu_rel * w_slip);
                }
            }
            MechHeatKind::Bearing { .. } => {}
        }
    }
}

/// Samples mechanical dissipation powers [W] immediately after Chrono advances `[t, t + dt]` and
/// injects them into the coupled `ThermalNet` external exchanges (negative `q` = heat entering node).
pub fn mech_heat_after(
    entries: &mut [MechHeatEntry],
    sim: &mut Sim,
    mut th: Option<&mut crate::thermal_net::Runtime>,
) {
    for e in entries.iter_mut() {
        let p_w = match &e.kind {
            MechHeatKind::ClutchBrake { item_id, .. } => {
                sim.item_get(*item_id).get(3).copied().unwrap_or(0.0).max(0.0)
            }
            MechHeatKind::JointBrake { item_id, ia, ib, axis_local_b, .. } => {
                let vals = sim.item_get(*item_id);
                let tau = [
                    vals.get(3).copied().unwrap_or(0.0),
                    vals.get(4).copied().unwrap_or(0.0),
                    vals.get(5).copied().unwrap_or(0.0),
                ];
                let wa = if *ia >= 0 {
                    let s = sim.body_get(*ia);
                    [s[10], s[11], s[12]]
                } else {
                    [0.0; 3]
                };
                let (wb, axis_w) = if *ib >= 0 {
                    let s = sim.body_get(*ib);
                    ([s[10], s[11], s[12]], qrot([s[3], s[4], s[5], s[6]], *axis_local_b))
                } else {
                    ([0.0; 3], *axis_local_b)
                };
                let w_slip = dot3(sub(wa, wb), axis_w);
                let tau_ax = dot3(tau, axis_w);
                (tau_ax * w_slip).abs()
            }
            MechHeatKind::Bearing { item_id, power_idx, .. } => {
                sim.item_get(*item_id).get(*power_idx).copied().unwrap_or(0.0).max(0.0)
            }
            MechHeatKind::SpringDamper { item_id, c0, c_temp_tc, c_t_ref, .. } => {
                let c_eff = if *c_temp_tc != 0.0 {
                    c0 * (c_temp_tc * (e.temp_k - c_t_ref)).exp().clamp(0.05, 20.0)
                } else {
                    *c0
                };
                let rate = sim.item_get(*item_id).get(1).copied().unwrap_or(0.0);
                (c_eff * rate * rate).max(0.0)
            }
            MechHeatKind::Gear { item_id, s_in, eta, .. } => {
                let t_in = sim.item_get(*item_id).first().copied().unwrap_or(0.0);
                let w_in = sim.shaft_get(*s_in)[1];
                ((1.0 - eta) * (t_in * w_in).abs()).max(0.0)
            }
            MechHeatKind::Planetary { item_id, s_carrier, s_sun, eta, .. } => {
                let t_sun = sim.item_get(*item_id).get(2).copied().unwrap_or(0.0);
                let w_rel = sim.shaft_get(*s_sun)[1] - sim.shaft_get(*s_carrier)[1];
                ((1.0 - eta) * (t_sun * w_rel).abs()).max(0.0)
            }
            MechHeatKind::TorqueConverter { item_id, s_imp, s_turb, s_stator, visc_drag, visc_beta, visc_t_ref, .. } => {
                let vals = sim.item_get(*item_id);
                let t_in = vals.first().copied().unwrap_or(0.0);
                let t_out = vals.get(1).copied().unwrap_or(0.0);
                let w_i = sim.shaft_get(*s_imp)[1];
                let w_t = sim.shaft_get(*s_turb)[1];
                let w_st = sim.shaft_get(*s_stator)[1];
                let p_hydro = (-t_in * (w_i - w_st) - t_out * (w_t - w_st)).max(0.0);
                let p_visc = if *visc_drag > 0.0 {
                    let mu_rel = if *visc_beta != 0.0 {
                        (visc_beta * (1.0 / e.temp_k.max(1.0) - 1.0 / visc_t_ref.max(1.0))).exp().clamp(0.1, 10.0)
                    } else {
                        1.0
                    };
                    visc_drag * mu_rel * (w_i - w_t).powi(2)
                } else {
                    0.0
                };
                p_hydro + p_visc
            }
        };
        e.last_power_w = if p_w.is_finite() { p_w } else { 0.0 };
        if let (Some(th_rt), Some(ei)) = (th.as_deref_mut(), e.ext_idx) {
            let t_k = th_rt.ext_temp(ei);
            th_rt.ext_set(ei, 0.0, t_k, -e.last_power_w);
        }
    }
}

/// Pulls updated node temperatures [K] from `ThermalNet` back into mechanical heat entries
/// (and immediately refreshes shared bearing temperature atomics).
pub fn mech_heat_pull_temp(entries: &mut [MechHeatEntry], th: &crate::thermal_net::Runtime) {
    for e in entries.iter_mut() {
        let Some(ei) = e.ext_idx else { continue };
        let t_k = th.ext_temp(ei);
        e.temp_k = t_k;
        if let MechHeatKind::Bearing { temp_atomic, .. } = &e.kind {
            temp_atomic.store(t_k.to_bits(), Ordering::Relaxed);
        }
    }
}
