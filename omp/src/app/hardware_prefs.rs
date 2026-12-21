//! Local Hardware & Compute settings panel (Preferences → Hardware).
//!
//! Displays detected local CPU, memory, GPU, and accelerated solver backends, lets users
//! adjust active-study compute overrides (`study.multicore`, `study.threads`), and manages
//! persistent local runtime defaults (`<config>/hardware.json`) applied via
//! [`omp::exec::set_hardware_settings`].

use super::{icons, numfield, theme, viewkit};
use eframe::egui::{self, RichText, Stroke};
use omp::exec::{HardwareSettings, SphGpuMode};
use omp::model::{MulticoreMode, Project};
use omp::preflight::{HostCapabilities, format_bytes};
use std::path::PathBuf;

/// Actions emitted by [`show_contents`].
#[derive(Default)]
pub(super) struct HardwareAction {
    pub project_changed: bool,
    pub open_study_setup: bool,
}

fn prefs_path() -> PathBuf {
    omp::mcp::config::config_dir().join("hardware.json")
}

/// Loads persisted local hardware compute defaults from disk into `omp::exec`.
pub(super) fn init() {
    if cfg!(test) {
        return;
    }
    if let Ok(raw) = std::fs::read_to_string(prefs_path())
        && let Ok(cfg) = serde_json::from_str::<HardwareSettings>(&raw)
    {
        omp::exec::set_hardware_settings(cfg);
    }
}

fn save(cfg: HardwareSettings) {
    omp::exec::set_hardware_settings(cfg);
    if cfg!(test) {
        return;
    }
    let path = prefs_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&cfg) {
        let _ = std::fs::write(path, json);
    }
}

fn env_is_set(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn kv_row(ui: &mut egui::Ui, label: &str, value: &str, dark: bool) {
    ui.label(RichText::new(label).size(12.0).color(theme::ink_muted(dark)));
    ui.label(RichText::new(value).size(12.0).color(theme::ink_primary(dark)));
    ui.end_row();
}

fn env_override_note(ui: &mut egui::Ui, var: &str, val: &str, dark: bool) {
    ui.label(
        RichText::new(format!("Overridden by {var}={val} in environment"))
            .small()
            .color(theme::warn(dark)),
    );
}

/// Renders the Hardware & Compute tab inside the Preferences sheet/window.
pub(super) fn show_contents(
    ui: &mut egui::Ui,
    project: &mut Project,
    hw_label: &str,
    version_lines: &[String],
) -> HardwareAction {
    let mut act = HardwareAction::default();
    let dark = ui.visuals().dark_mode;

    // Cache HostCapabilities in egui memory so opening Hardware refreshes only on demand.
    let cap_id = egui::Id::unique("prefs_hw_host_caps");
    let mut caps: HostCapabilities = ui.ctx().data_mut(|d| {
        d.get_temp_mut_or_insert_with(cap_id, omp::preflight::host_capabilities).clone()
    });
    let probed_cfd_id = egui::Id::unique("prefs_hw_cfd_probed");
    let mut cfd_probed = ui.ctx().data(|d| d.get_temp::<bool>(probed_cfd_id).unwrap_or(false));

    egui::ScrollArea::vertical().id_salt("prefs_hardware").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.heading("Hardware & Compute");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(icons::button(icons::ui::RELOAD, "Refresh")).clicked() {
                    caps = omp::preflight::host_capabilities();
                    ui.ctx().data_mut(|d| d.insert_temp(cap_id, caps.clone()));
                }
            });
        });
        ui.label(
            RichText::new("Local CPU, GPU, and memory settings used by solvers on this machine.")
                .small()
                .color(theme::ink_muted(dark)),
        );
        ui.add_space(theme::SP_SM);

        // 1. Detected local hardware overview
        viewkit::card(ui, "Detected hardware", None, |ui| {
            let logical = omp::exec::hw_logical_cores();
            let perf = omp::exec::hw_perf_cores();
            let eff_perf = omp::exec::performance_cores();
            let cpu_txt = if perf < logical {
                format!("{logical} logical cores ({perf} performance, active compute target: {eff_perf})")
            } else {
                format!("{logical} logical cores (active compute target: {eff_perf})")
            };
            let ram_txt = if caps.total_ram_bytes > 0 {
                format!(
                    "{} available / {} total",
                    format_bytes(caps.available_ram_bytes),
                    format_bytes(caps.total_ram_bytes)
                )
            } else {
                "Unavailable".into()
            };
            let gpu_txt = match (&caps.gpu_name, caps.gpu_vram_bytes) {
                (Some(name), Some(vram)) if vram > 0 => format!("{name} ({} VRAM)", format_bytes(vram)),
                (Some(name), _) => name.clone(),
                (None, _) if !hw_label.is_empty() => hw_label.to_string(),
                _ => "None detected (CPU rendering)".into(),
            };
            let mc_txt = if omp::chrono::multicore_available() {
                "Available (OpenMP)".to_string()
            } else {
                "Not included in this build".to_string()
            };

            egui::Grid::new("prefs_hw_overview_grid")
                .num_columns(2)
                .spacing([16.0, 5.0])
                .show(ui, |ui| {
                    kv_row(ui, "CPU", &cpu_txt, dark);
                    kv_row(ui, "Memory", &ram_txt, dark);
                    kv_row(ui, "GPU / Graphics", &gpu_txt, dark);
                    kv_row(ui, "Chrono Multicore", &mc_txt, dark);
                });

            // Relevant compute & GPU backend version lines
            let compute_lines: Vec<&str> = version_lines
                .iter()
                .map(String::as_str)
                .filter(|l| {
                    l.starts_with("omp-gpu")
                        || l.starts_with("omp-lbm")
                        || l.starts_with("omp-mpm")
                        || l.starts_with("omp-vbd")
                        || l.starts_with("Metal")
                        || l.starts_with("CUDA")
                        || l.starts_with("Vulkan")
                        || l.starts_with("DirectX 12")
                        || l.starts_with("Intel oneMKL")
                        || l.starts_with("Apple Accelerate")
                })
                .collect();
            if !compute_lines.is_empty() {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(theme::medium("Installed compute backends & helpers"))
                    .id_salt("prefs_hw_backends")
                    .default_open(false)
                    .show(ui, |ui| {
                        for line in compute_lines {
                            ui.label(RichText::new(line).monospace().size(11.0).color(theme::ink_secondary(dark)));
                        }
                    });
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.small_button(if cfd_probed { "CFD compute devices detected" } else { "Detect CFD GPU devices" }).clicked() {
                    cfd_probed = true;
                    ui.ctx().data_mut(|d| d.insert_temp(probed_cfd_id, true));
                }
                if let Some(ev) = env_is_set(omp::exec::CFD_DEVICES_ENV) {
                    ui.label(
                        RichText::new(format!("OMP_CFD_DEVICES={ev}"))
                            .monospace()
                            .size(11.0)
                            .color(theme::info(dark)),
                    );
                }
            });
            if cfd_probed {
                match omp::cfd::link::device_info_list() {
                    Some(devs) if !devs.is_empty() => {
                        ui.add_space(4.0);
                        egui::Frame::new()
                            .fill(theme::panel_alt_fill(dark))
                            .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                            .corner_radius(theme::r_sm())
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                for dev in devs {
                                    let kind = if dev.is_gpu { "GPU" } else { "CPU" };
                                    let mem = if dev.mem_mb > 0 { format!(" · {} MB", dev.mem_mb) } else { String::new() };
                                    let rt = if dev.runtime.is_empty() { String::new() } else { format!(" · {}", dev.runtime) };
                                    ui.label(
                                        RichText::new(format!("[{}] {} ({kind}{rt}{mem})", dev.id, dev.name))
                                            .monospace()
                                            .size(11.0)
                                            .color(theme::ink_secondary(dark)),
                                    );
                                }
                            });
                    }
                    _ => {
                        ui.label(
                            RichText::new("No CFD GPU helper devices reported (install omp-gpu / omp-lbm or run CPU fallback).")
                                .small()
                                .color(theme::ink_muted(dark)),
                        );
                    }
                }
            }
        });
        ui.add_space(theme::SP_SM);

        // 2. Active model study compute overrides
        viewkit::card(ui, "Active study overrides", Some("Saved with the current model file"), |ui| {
            let st = &mut project.study;
            egui::Grid::new("prefs_hw_study_grid")
                .num_columns(2)
                .spacing([16.0, 8.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Chrono Multicore").size(12.0));
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("prefs_hw_multicore")
                            .selected_text(st.multicore.name())
                            .width(200.0)
                            .show_ui(ui, |ui| {
                                for m in MulticoreMode::ALL {
                                    if ui.selectable_value(&mut st.multicore, m, m.name()).changed() {
                                        act.project_changed = true;
                                    }
                                }
                            });
                        if !omp::chrono::multicore_available() {
                            ui.label(RichText::new("not in build").small().color(theme::ink_muted(dark)));
                        }
                    });
                    ui.end_row();

                    ui.label(RichText::new("Study CPU threads (0 = auto)").size(12.0));
                    ui.horizontal(|ui| {
                        if numfield::bounded_drag(ui, &mut st.threads, 0.0, 256.0, |dv| dv).changed() {
                            act.project_changed = true;
                        }
                        if st.threads > 0 && ui.small_button("Auto").clicked() {
                            st.threads = 0;
                            act.project_changed = true;
                        }
                    });
                    ui.end_row();
                });

            ui.add_space(6.0);
            if ui.small_button("Open Study → Solver and time…").clicked() {
                act.open_study_setup = true;
            }
        });
        ui.add_space(theme::SP_SM);

        // 3. Local compute defaults (app-wide, persisted to hardware.json)
        let mut cfg = omp::exec::hardware_settings();
        let before = cfg;
        viewkit::card(
            ui,
            "Local compute defaults",
            Some("Applied across all models on this machine (environment variables take precedence)"),
            |ui| {
                egui::Grid::new("prefs_hw_defaults_grid")
                    .num_columns(2)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Default thread cap (0 = auto)").size(12.0))
                            .on_hover_text("Caps CPU solver threads when the study leaves Threads = 0.");
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                numfield::bounded_drag(ui, &mut cfg.default_threads, 0.0, 256.0, |dv| dv);
                                if cfg.default_threads > 0 && ui.small_button("Auto").clicked() {
                                    cfg.default_threads = 0;
                                }
                            });
                            if let Some(ev) = env_is_set("OMP_THREADS_OVERRIDE") {
                                env_override_note(ui, "OMP_THREADS_OVERRIDE", &ev, dark);
                            } else if let Some(ev) = env_is_set("OMP_NUM_THREADS") {
                                env_override_note(ui, "OMP_NUM_THREADS", &ev, dark);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("Hybrid CPU cores").size(12.0))
                            .on_hover_text("On Apple Silicon or big.LITTLE CPUs, keeping efficiency cores excluded avoids barrier stalls.");
                        ui.vertical(|ui| {
                            ui.checkbox(&mut cfg.use_efficiency_cores, "Include efficiency cores in parallel loops");
                            if let Some(ev) = env_is_set("OMP_PERF_CORES") {
                                env_override_note(ui, "OMP_PERF_CORES", &ev, dark);
                            } else if let Some(ev) = env_is_set("OMP_USE_EFFICIENCY_CORES") {
                                env_override_note(ui, "OMP_USE_EFFICIENCY_CORES", &ev, dark);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("Max parallel cases (0 = auto)").size(12.0))
                            .on_hover_text("Limits how many parametric cases execute concurrently.");
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                numfield::bounded_drag(ui, &mut cfg.max_parallel_cases, 0.0, 64.0, |dv| dv);
                                if cfg.max_parallel_cases > 0 && ui.small_button("Auto").clicked() {
                                    cfg.max_parallel_cases = 0;
                                }
                            });
                            if let Some(ev) = env_is_set(omp::exec::MAX_PARALLEL_CASES_ENV) {
                                env_override_note(ui, omp::exec::MAX_PARALLEL_CASES_ENV, &ev, dark);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("SPH GPU compute").size(12.0))
                            .on_hover_text("Controls wgpu Metal/Vulkan/DX12 offload for DFSPH fluid solvers.");
                        ui.vertical(|ui| {
                            egui::ComboBox::from_id_salt("prefs_hw_sph_gpu")
                                .selected_text(cfg.sph_gpu.label())
                                .width(230.0)
                                .show_ui(ui, |ui| {
                                    for mode in SphGpuMode::ALL {
                                        ui.selectable_value(&mut cfg.sph_gpu, mode, mode.label());
                                    }
                                });
                            if let Some(ev) = env_is_set("OMP_SPH_GPU") {
                                env_override_note(ui, "OMP_SPH_GPU", &ev, dark);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("WBM memory limit [GB] (0 = auto)").size(12.0))
                            .on_hover_text("Safety ceiling for WBM acoustic solves; 0 uses ~92% of host RAM.");
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::DragValue::new(&mut cfg.wbm_max_gb)
                                        .range(0.0..=512.0)
                                        .speed(0.5)
                                        .max_decimals(1)
                                        .suffix(" GB"),
                                );
                                if cfg.wbm_max_gb > 0.0 && ui.small_button("Auto").clicked() {
                                    cfg.wbm_max_gb = 0.0;
                                }
                            });
                            if let Some(ev) = env_is_set("OMP_WBM_MAX_GB") {
                                env_override_note(ui, "OMP_WBM_MAX_GB", &ev, dark);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new("Pre-run safety checks").size(12.0))
                            .on_hover_text("Warn and ask for confirmation before starting runs estimated to strain local RAM or VRAM.");
                        ui.checkbox(
                            &mut cfg.preflight_warnings,
                            "Warn before runs that may exceed local RAM / VRAM",
                        );
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.small_button("Reset defaults").clicked() {
                        cfg = HardwareSettings::default();
                    }
                    if std::env::var_os("OMP_SOFTWARE_3D").is_some() {
                        ui.label(
                            RichText::new("3D viewport: software fallback active (OMP_SOFTWARE_3D)")
                                .small()
                                .color(theme::warn(dark)),
                        );
                    }
                });
            },
        );
        if cfg != before {
            save(cfg);
        }
    });

    act
}
