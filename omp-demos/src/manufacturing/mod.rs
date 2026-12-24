//! Welding, machining, additive manufacturing, and factory workcell example models.

crate::demo_group! {
    mfg_butt_weld_goldak_thermal: "3D", "Manufacturing", "Butt-weld Goldak 3D thermal & arc-loss fault (cases)", "";
    mfg_tjoint_weld_distortion: "3D", "Manufacturing", "Fillet weld bead on a T-joint flange: distortion and clamping restraint (cases)", "";
    mfg_bolted_flange_step_assembly: "3D", "Manufacturing", "Bolted raised-face pipe flange - pretension and joint diagram", "";
    mfg_cnc_vmc_spindle_chatter_thermal: "0D+3D", "Manufacturing", "CNC VMC spindle regenerative chatter, ballscrew servo & thermal growth (cases)", "", Advanced;
    mfg_cnc_lathe_turning_forces: "0D+1D+3D", "Manufacturing", "CNC slant-bed lathe - Kienzle turning forces, shaft deflection & spindle power", "";
    mfg_mpm_orthogonal_chip_cutting: "3D", "Manufacturing", "MPM orthogonal chip cutting of a soft model material - Merchant shear-plane estimate", "", Advanced;
    mfg_fibre_laser_cutting_distortion: "3D", "Manufacturing", "Fiber laser sheet cutting - Gaussian HAZ width and thermal warpage (cases)", "";
    mfg_waam_robot_cell_deposition: "3D", "Manufacturing", "WAAM robotic multi-pass deposition - interpass cooling and distortion (cases)", "", Advanced;
    mfg_lpbf_metal_printer_multiphysics: "3D", "Manufacturing", "LPBF metal printer - layer-birth inherent strain, recoater clearance & compensation (cases)", "", Advanced;
    mfg_large_format_pellet_extrusion_warp: "0D+3D", "Manufacturing", "Large-format pellet extrusion - heated bed cooling and polymer warpage (cases)", "";
    mfg_plc_mdr_conveyor_vision_line: "0D+3D", "Manufacturing", "PLC 6-zone MDR accumulation conveyor & vision tunnel (cases)", "", Advanced;
    mfg_plc_cobot_cnc_tending_cell: "0D+3D", "Manufacturing", "PLC SFC cobot CNC tending cell & door interlock fault (cases)", "", Advanced;
    mfg_amr_factory_lidar_nav: "0D+3D", "Manufacturing", "AMR factory aisle navigation - diff-drive & 720-ray LiDAR localization", "", Advanced;
    mfg_robot_camera_weld_inspect: "3D", "Manufacturing", "Robotic camera thermal weld inspection & arc-loss detection (cases)", "", Advanced;
    mfg_battery_module_assembly_station: "0D+3D", "Manufacturing", "EV battery module compression & fastening station - PLC interlock & bolt joint", "", Advanced;
    mfg_control_cabinet_cht_cables: "0D+3D", "Manufacturing", "DIN-rail control cabinet lumped thermal network & obstacle-avoiding cable harness (cases)", "";
    mfg_workcell_reach_tipping_opt: "0D+3D", "Manufacturing", "Robotic welding workcell reach, tipping margin & cycle-time optimization", "", Advanced;
    mfg_virtual_welding_cell_flagship: "0D+3D", "Manufacturing", "Virtual robotic welding & manufacturing cell - PLC, VBD tarp, Goldak FEA, vision & LiDAR (cases)", "", Flagship;
}
