//! OpenMultiPhysics GUI entry point.
// release builds on Windows are a GUI-subsystem program: no console window next to the app
// (omp-cli and omp-mcp stay console programs)
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;

/// Window / taskbar icon (`scripts/make_icon.py` writes assets/icon.png).
fn app_icon() -> eframe::egui::IconData {
    match image::load_from_memory(include_bytes!("../../assets/icon.png")) {
        Ok(img) => {
            let img = img.to_rgba8();
            eframe::egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() }
        }
        Err(_) => eframe::egui::IconData::default(),
    }
}

fn main() -> eframe::Result<()> {
    // Multi-call dispatch: on Unix portable packages, omp-cli / omp-mcp / omp-server / omp-stream / omp-worker
    // are symlinks to this single binary, sharing the entire solver & CAD payload without duplicating it.
    if omp::entrypoints::dispatch_multicall() {
        return Ok(());
    }
    // first: puts the bundled libraries on the search path (Windows) before anything reaches the C bridges
    omp::platform::init();
    // before MKL / OpenMP start: the Intel OpenMP runtime must not busy-wait next to the other threads
    wbm::sparse::init_runtime();
    omp::platform::preload();   // Windows: load the delay-loaded DLLs now, with a clear message if one is missing
    // scripted scene check without a window (hashes and software renderings of every 3D example, see app/scene_baseline.rs)
    if let Some(dir) = std::env::var_os("OMP_SCENE_BASELINE") {
        if let Err(e) = app::run_scene_baseline(std::path::Path::new(&dir)) {
            eprintln!("scene baseline: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let win_size = std::env::var("OMP_WINDOW_SIZE")
        .ok()
        .and_then(|s| {
            let (w, h) = s.split_once('x').or_else(|| s.split_once('X'))?;
            let w: f32 = w.trim().parse().ok()?;
            let h: f32 = h.trim().parse().ok()?;
            (w >= 640.0 && h >= 480.0).then_some([w, h])
        })
        .unwrap_or([1600.0, 980.0]);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size(win_size)
            .with_min_inner_size([1000.0, 640.0])
            .with_title("OpenMultiPhysics")
            .with_icon(app_icon())
            // the app draws its own title bar: macOS keeps its traffic lights over the content,
            // Windows / Linux lose the OS frame (the app adds window controls and resize handles)
            .with_decorations(cfg!(target_os = "macos"))
            .with_fullsize_content_view(cfg!(target_os = "macos"))
            .with_titlebar_shown(!cfg!(target_os = "macos"))
            .with_title_shown(!cfg!(target_os = "macos")),
        ..Default::default()
    };
    // graphics backend: DX12 first on Windows (Vulkan flickers on many setups); OMP_RENDERER=wgpu|dx12|vulkan|gl|glow overrides
    let mut options = configure_renderer(options);
    // the device request of the renderer: the optional hardware features (mesh shaders, ray queries) the adapter reports, with the
    // limits its geometry and tracing paths need; an adapter without them gets the plain request
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        use omp::render::gpu_caps::{DeviceWant, GpuCaps, device_descriptor};
        setup.device_descriptor = std::sync::Arc::new(|adapter| device_descriptor(adapter, &GpuCaps::from_adapter(adapter), DeviceWant::default(), "omp device").0);
    }
    eframe::run_native("OpenMultiPhysics", options, Box::new(|cc| Ok(Box::new(app::OmpApp::new(cc)))))
}

fn configure_renderer(mut options: eframe::NativeOptions) -> eframe::NativeOptions {
    use eframe::egui_wgpu::WgpuSetup;
    use eframe::wgpu::{Backend, Backends, DeviceType};
    let choice = ["OMP_RENDERER", "WBM_RENDERER"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());
    let explicit = choice.as_deref().filter(|c| !matches!(*c, "wgpu" | "auto" | "default"));
    if explicit == Some("glow") {
        options.renderer = eframe::Renderer::Glow;
        return options;
    }
    options.renderer = eframe::Renderer::Wgpu;
    let only = match explicit {
        Some("dx12" | "d3d12") => Some(Backends::DX12),
        Some("vulkan" | "vk") => Some(Backends::VULKAN),
        Some("metal") => Some(Backends::METAL),
        Some("gl" | "opengl" | "gles") => Some(Backends::GL),
        _ => None,
    };
    if let WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        if let Some(b) = only {
            setup.instance_descriptor.backends = b;
        } else if cfg!(windows) && std::env::var_os("WGPU_BACKEND").is_none() {
            setup.native_adapter_selector = Some(std::sync::Arc::new(|adapters, surface| {
                adapters
                    .iter()
                    .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
                    .max_by_key(|a| {
                        let i = a.get_info();
                        let api = match i.backend {
                            Backend::Dx12 => 3,
                            Backend::Vulkan => 2,
                            _ => 1,
                        };
                        let kind = match i.device_type {
                            DeviceType::DiscreteGpu => 4,
                            DeviceType::IntegratedGpu => 3,
                            DeviceType::VirtualGpu => 2,
                            DeviceType::Other => 1,
                            DeviceType::Cpu => 0,
                        };
                        (kind > 0, api, kind)
                    })
                    .cloned()
                    .ok_or_else(|| "no graphics adapter can present to the window".to_string())
            }));
        }
    }
    options
}
