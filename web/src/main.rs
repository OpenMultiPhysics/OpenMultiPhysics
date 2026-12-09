//! omp-web: single-user browser front end for a local omp-server. `trunk build` / wasm-bindgen produce the WASM bundle served by
//! the server; `cargo run -p omp-web` runs the same UI natively against a running server.

mod api;
mod app;
mod net;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1200.0, 760.0]).with_title("OpenMultiPhysics Web"),
        ..Default::default()
    };
    eframe::run_native("OpenMultiPhysics Web", opts, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;
    wasm_bindgen_futures::spawn_local(async {
        let canvas = eframe::web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("omp_canvas"))
            .and_then(|e| e.dyn_into::<eframe::web_sys::HtmlCanvasElement>().ok())
            .expect("index.html needs <canvas id=\"omp_canvas\">");
        let started = eframe::WebRunner::new().start(canvas, eframe::WebOptions::default(), Box::new(|cc| Ok(Box::new(app::App::new(cc))))).await;
        if let Some(loading) = eframe::web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("loading")) {
            loading.set_inner_html(if started.is_ok() { "" } else { "The web front end failed to start (WebGL2 needed). See the browser console." });
        }
    });
}
