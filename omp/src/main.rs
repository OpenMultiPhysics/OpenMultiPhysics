//! OpenMultiPhysics GUI entry point.

mod app;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 980.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_title("OpenMultiPhysics"),
        ..Default::default()
    };
    eframe::run_native("OpenMultiPhysics", options, Box::new(|cc| Ok(Box::new(app::OmpApp::new(cc)))))
}
