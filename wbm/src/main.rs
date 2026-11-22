//! WBM Acoustics: interactive application for 2D/3D acoustic problems solved with the
//! wave based method.

mod app;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1500.0, 950.0]).with_min_inner_size([900.0, 600.0]).with_title("WBM Acoustics"),
        ..Default::default()
    };
    eframe::run_native("WBM Acoustics", options, Box::new(|cc| Ok(Box::new(app::WbmApp::new(cc)))))
}
