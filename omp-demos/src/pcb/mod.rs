//! Printed-circuit-board and chiplet SI/PI/thermal/EMI example models.

crate::demo_group! {
    pcb_buck_hot_loop_thermal: "0D", "Electrical circuits", "PCB buck converter - switching hot loop, DELPHI thermal package and life", "", Flagship;
    pcb_mixed_signal_fpga_adc_si_pi: "0D", "Electrical circuits", "PCB mixed-signal FPGA + ADC - 4-tier PDN target impedance and MTL crosstalk (AC sweep)", "";
    pcb_usb_diff_pair_plane_split: "0D", "Electrical circuits", "PCB USB differential pair - continuous plane versus reference-plane split (cases)", "";
    pcb_chiplet_2p5d_tsv_thermal_warpage: "0D+3D", "Applications", "2.5D chiplet interposer - TSV thermal spreading, micro-bump fatigue and 3D CTE warpage", "", Flagship;
}
