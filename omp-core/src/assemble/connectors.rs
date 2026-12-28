//! Connector assembly: rigid attachments, mechanical joints, springs/dampers, gears/drivelines,
//! motors, couplings, probes, and vehicle/analysis connectors.

use super::bcs::boundary_condition;
use super::{
    AnalysisReq, Anchor, ArrowMeta, ArrowSrc, Ctx, Extent, LinkStyle, NodeSet, P, Probe, Ref, Target, Visual,
    dot3, parse_points, qrot,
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
    const TOOTH_HELP: &str = "number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry";
    const SHAFT_AXIS_HELP: &str = "direction of both parallel shafts, in the frame of body A at the start; body B takes the same direction in space";
    const MODULE_HELP: &str = "Normal module [mm] (0 = infer from pitch radius or default 3 mm).";
    const HELIX_HELP: &str = "Helix angle [deg] (0 = spur gear; non-zero = helical gear).";
    const FACE_WIDTH_HELP: &str = "Common working face width [mm] (0 = infer 10·m_n or default 25 mm).";
    const TVM_POST_HELP: &str = "Include time-varying mesh stiffness modulation in NVH post-analysis.";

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
        pub struct Gear3dParams {
            ra: num("Primitive radius A", "Main", "m", 0.1),
            rb: num("Primitive radius B", "Main", "m", 0.2),
            teeth_a: int("Teeth A", "Main", 0).help(TOOTH_HELP),
            teeth_b: int("Teeth B", "Main", 0).help(TOOTH_HELP),
            epicyclic: boolean("Internal (epicyclic) gear", "Main", false),
            axis: vec3("Shaft axis (body A frame)", "Main", "-", [0.0, 0.0, 1.0]).help(SHAFT_AXIS_HELP),
            alpha: num("Pressure angle", "Main", "deg", 20.0),
            beta: num("Helix angle", "Main", "deg", 0.0),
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
        pub struct RackPinionParams {
            radius: num("Pinion radius", "Main", "m", 0.05),
            alpha: num("Pressure angle", "Main", "deg", 20.0),
            pinion_pos: vec3("Pinion center (absolute)", "Main", "m", [0.0; 3])
                .help("Center of the pinion pitch circle in absolute world coordinates [m]."),
            pinion_axis: vec3("Pinion axis (absolute)", "Main", "-", [0.0, 0.0, 1.0])
                .help("Pinion rotation axis direction [-] in absolute world coordinates (normalized automatically)."),
            rack_dir: vec3("Rack direction (absolute)", "Main", "-", [1.0, 0.0, 0.0])
                .help("Rack translation direction [-] in absolute world coordinates (normalized automatically; perpendicular to the pinion axis)."),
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
            ratio: num("Transmission ratio", "Main", "-", 0.5)
                .help("speed ratio ω_out / ω_in; negative when the output turns against the input (external gear pair)"),
            teeth_in: int("Teeth input", "Main", 0)
                .help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
            teeth_out: int("Teeth output", "Main", 0)
                .help("number of teeth of the output gear (see Teeth input)"),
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
            module_mm: num("Normal module m_n", "Geometry / NVH", "mm", 0.0).help(MODULE_HELP),
            pressure_angle_deg: num("Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Geometry / NVH", "deg", 0.0).help(HELIX_HELP),
            face_width_mm: num("Face width b", "Geometry / NVH", "mm", 0.0).help(FACE_WIDTH_HELP),
            tip_relief_um: num("Tip relief C_a", "Geometry / NVH", "µm", 0.0),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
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
        pub struct ElasticGearParams {
            ra: num("Primitive radius A", "Main", "m", 0.05),
            rb: num("Primitive radius B", "Main", "m", 0.1),
            teeth_a: int("Teeth A", "Main", 0).help(TOOTH_HELP),
            teeth_b: int("Teeth B", "Main", 0).help(TOOTH_HELP),
            internal: boolean("Internal gear", "Main", false),
            k: num("Teeth stiffness", "Main", "N/m", 1e8),
            c: num("Teeth damping", "Main", "N·s/m", 1e3),
            module_mm: num("Normal module m_n", "Geometry / NVH", "mm", 0.0).help(MODULE_HELP),
            pressure_angle_deg: num("Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Geometry / NVH", "deg", 0.0).help(HELIX_HELP),
            face_width_mm: num("Face width b", "Geometry / NVH", "mm", 0.0).help(FACE_WIDTH_HELP),
            tip_relief_um: num("Tip relief C_a", "Geometry / NVH", "µm", 0.0),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false)
                .help("Modulate elastic_gear mesh stiffness k_m(θ) and static transmission error e(θ) at tooth-pass harmonics."),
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
            ratio: num("Transmission ratio", "Main", "-", -0.5)
                .help("speed ratio ω_out / ω_in (the inverse of a reduction ratio i = ω_in / ω_out); negative for an external gear pair, so a 3.5:1 reduction of an external pair is −1/3.5"),
            teeth_in: int("Teeth input", "Main", 0)
                .help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
            teeth_out: int("Teeth output", "Main", 0)
                .help("number of teeth of the output gear (see Teeth input)"),
            eta: num("Mesh efficiency η", "Losses", "-", 1.0)
                .help("Meshing efficiency η in (0, 1]; 1.0 = ideal lossless gear. When η < 1, mesh loss P_loss = (1 − η)·|T_in·ω_in| adds input drag torque and feeds heat into the optional 'heat' interface."),
            module_mm: num("Normal module m_n", "Geometry / NVH", "mm", 0.0).help(MODULE_HELP),
            pressure_angle_deg: num("Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Geometry / NVH", "deg", 0.0).help(HELIX_HELP),
            face_width_mm: num("Face width b", "Geometry / NVH", "mm", 0.0).help(FACE_WIDTH_HELP),
            tip_relief_um: num("Tip relief C_a", "Geometry / NVH", "µm", 0.0),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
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
            t0: num("Ordinary ratio", "Main", "-", -2.5)
                .help("Willis ordinary speed ratio t0 = ω_sun / ω_ring with the carrier held (ω_sun = (1 − t0)·ω_carrier + t0·ω_ring; −Z_ring / Z_sun for a standard internal-ring epicyclic set, must not equal 1; overridden when both tooth counts are nonzero)"),
            teeth_sun: int("Teeth sun", "Main", 0)
                .help("number of teeth of the sun gear; give both counts (0 = not given: t0 is used as entered); then t0 = −z_ring / z_sun"),
            teeth_ring: int("Teeth ring", "Main", 0)
                .help("number of teeth of the ring gear (see Teeth sun)"),
            eta: num("Mesh efficiency η", "Losses", "-", 1.0)
                .help("Carrier-frame rolling mesh efficiency η in (0, 1]; 1.0 = ideal lossless planetary set. When η < 1, internal mesh drag acts between sun and carrier and feeds loss power into the optional 'heat' interface."),
            module_mm: num("Normal module m_n", "Geometry / NVH", "mm", 0.0).help(MODULE_HELP),
            pressure_angle_deg: num("Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
            helix_angle_deg: num("Helix angle β", "Geometry / NVH", "deg", 0.0).help(HELIX_HELP),
            face_width_mm: num("Face width b", "Geometry / NVH", "mm", 0.0).help(FACE_WIDTH_HELP),
            tip_relief_um: num("Tip relief C_a", "Geometry / NVH", "µm", 0.0),
            time_varying_mesh: boolean("Time-varying mesh stiffness", "Geometry / NVH", false).help(TVM_POST_HELP),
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
            let (id, glyph_data) = match def.kind {
                "gear_3d" => {
                    let gp = params::Gear3dParams::try_read(p)?;
                    let [ra, rb] = pair_radii(gp.ra, gp.rb, gp.teeth_a, gp.teeth_b)?;
                    let teeth = [gp.teeth_a.max(0) as u32, gp.teeth_b.max(0) as u32];
                    let mut data = vec![ra, rb, gp.epicyclic as i32 as f64, gp.alpha, gp.beta];
                    if gp.shafts == "Absolute points" {
                        data.extend(gp.pos_a);
                        data.extend(gp.pos_b);
                        shafts = Some([gp.pos_a, gp.pos_b]);
                    }
                    let id = cx.sim.coupling3d_add(0, ia, ib, [0.0; 3], gp.axis, &data)?;
                    (id, Some((gp.axis, [ra, rb], teeth, gp.epicyclic)))
                }
                "pulley" => {
                    let pp = params::PulleyParams::try_read(p)?;
                    let [ra, rb] = pair_radii(pp.ra, pp.rb, pp.teeth_a, pp.teeth_b)?;
                    let teeth = [pp.teeth_a.max(0) as u32, pp.teeth_b.max(0) as u32];
                    let id = cx.sim.coupling3d_add(1, ia, ib, [0.0; 3], pp.axis, &[ra, rb])?;
                    (id, Some((pp.axis, [ra, rb], teeth, false)))
                }
                _ => {
                    let rp = params::RackPinionParams::try_read(p)?;
                    let d = rp.rack_dir;
                    let id = cx.sim.coupling3d_add(
                        3,
                        ia,
                        ib,
                        rp.pinion_pos,
                        rp.pinion_axis,
                        &[rp.radius, rp.alpha, d[0], d[1], d[2]],
                    )?;
                    (id, None)
                }
            };
            cx.reaction_channels(name, id, false);
            if let Some((axis, radii, teeth, internal)) = glyph_data {
                use crate::mechviz::glyph::{Glyph, GlyphKind};
                let kind = if def.kind == "pulley" { GlyphKind::Pulley } else { GlyphKind::Gear };
                // drawn on the shafts; the shaft axis is given in the frame of body A
                let [first, at] = match shafts {
                    Some([pa, pb]) => [anchor_local(cx, ia, pa), anchor_local(cx, ib, pb)],
                    None => [[0.0; 3]; 2],
                };
                cx.visuals.push(Visual::Glyph {
                    at: Anchor { body: ib, local: at },
                    first: Anchor { body: ia, local: first },
                    glyph: Glyph::coupling(kind, axis, radii, teeth, internal),
                    comp: comp.id,
                    name: name.into(),
                });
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
            let ratio = crate::mechviz::teeth::speed_ratio(gp.ratio, gp.teeth_in, gp.teeth_out)
                .map_err(|e| format!("{name}: {e}"))?;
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
                    let eg = params::ElasticGearParams::try_read(p)?;
                    let [ra, rb] = crate::mechviz::teeth::pair_radii(eg.ra, eg.rb, eg.teeth_a, eg.teeth_b)
                        .map_err(|e| format!("{name}: {e}"))?;
                    let mut pvec = vec![ra, rb, eg.internal as i32 as f64, eg.k, eg.c];
                    if eg.time_varying_mesh && ra > 0.0 && eg.k > 0.0 {
                        let (z1, z2) = if eg.teeth_a >= 6 && eg.teeth_b >= 6 {
                            (eg.teeth_a as u32, eg.teeth_b as u32)
                        } else {
                            let z1 = 20u32;
                            let z2 = ((z1 as f64) * rb / ra).round().clamp(12.0, 200.0) as u32;
                            (z1, z2)
                        };
                        let helix_deg = eg.helix_angle_deg.clamp(-45.0, 45.0);
                        let alpha_deg = eg.pressure_angle_deg.clamp(10.0, 35.0);
                        let mn = if eg.module_mm > 0.0 {
                            (eg.module_mm * 1e-3).clamp(0.0005, 0.05)
                        } else {
                            (2.0 * ra * helix_deg.to_radians().cos() / (z1 as f64)).clamp(0.0005, 0.05)
                        };
                        let width = if eg.face_width_mm > 0.0 {
                            (eg.face_width_mm * 1e-3).max(0.002)
                        } else {
                            (10.0 * mn).clamp(0.010, 0.12)
                        };
                        let mut pair = crate::gears::involute::InvoluteGearPair::helical(z1, z2, mn, helix_deg, width);
                        pair.pressure_angle_n_rad = alpha_deg.to_radians();
                        if eg.tip_relief_um > 0.0 {
                            let c_a = eg.tip_relief_um * 1e-6;
                            pair.micro.tip_relief_pinion_m = c_a;
                            pair.micro.tip_relief_wheel_m = c_a;
                        }
                        if let Ok(mesh) = crate::gears::involute::solve_mesh_cycle(&pair, 100.0, 64, 21)
                            && mesh.mean_stiffness_n_per_m > 0.0
                            && !mesh.stiffness_n_per_m.is_empty()
                        {
                            let n_samp = mesh.stiffness_n_per_m.len();
                            let k_scale = eg.k / mesh.mean_stiffness_n_per_m;
                            let mut ak = [0.0_f64; 3];
                            let mut bk = [0.0_f64; 3];
                            let mut ae = [0.0_f64; 3];
                            let mut be = [0.0_f64; 3];
                            let ste_mean = mesh.ste_m.iter().copied().sum::<f64>() / (n_samp as f64);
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
                                    let de = (ev - ste_mean) / ra;
                                    csk += dk * ca;
                                    snk += dk * sa;
                                    cse += de * ca;
                                    sne += de * sa;
                                }
                                let norm = 2.0 / (n_samp as f64);
                                ak[h] = csk * norm;
                                bk[h] = snk * norm;
                                ae[h] = cse * norm;
                                be[h] = sne * norm;
                            }
                            pvec.push(z1 as f64);
                            pvec.push(eg.k);
                            for h in 0..3 {
                                pvec.push(ak[h]);
                                pvec.push(bk[h]);
                            }
                            for h in 0..3 {
                                pvec.push(ae[h]);
                                pvec.push(be[h]);
                            }
                            cx.log.push(format!(
                                "{name}: time-varying mesh enabled (z1={z1}, β={helix_deg:.1}°, b={:.1} mm, k_mean={:.2e} N/m)",
                                width * 1e3,
                                eg.k
                            ));
                        }
                    }
                    let id = cx.sim.shaft_couple_add(9, sh("A"), sh("B"), -1, &pvec, -1, -1)?;
                    cx.gear_backlash_handles
                        .insert(name.to_string(), (id, Arc::new(AtomicU64::new(0.0_f64.to_bits()))));
                    cx.ch(name, "contact force", "N", Probe::Item(id, 0));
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
                    let ratio = crate::mechviz::teeth::speed_ratio(gp.ratio, gp.teeth_in, gp.teeth_out)
                        .map_err(|e| format!("{name}: {e}"))?;
                    let s_in = sh("in");
                    let id = cx.sim.shaft_couple_add(1, s_in, sh("out"), -1, &[ratio], -1, -1)?;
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
                    let t0 = crate::mechviz::teeth::willis_t0(pp.t0, pp.teeth_sun, pp.teeth_ring)
                        .map_err(|e| format!("{name}: {e}"))?;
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
