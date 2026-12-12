//! omp-web: single-user browser front end for a local omp-server. `trunk build` / wasm-bindgen produce the WASM bundle served by
//! the server; `cargo run -p omp-web` runs the same UI natively against a running server.

mod api;
mod app;
mod net;
mod theme;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 760.0])
            .with_title("OpenMultiPhysics Web"),
        ..Default::default()
    };
    eframe::run_native("OpenMultiPhysics Web", opts, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}

#[cfg(target_arch = "wasm32")]
fn show_fatal_banner(title: &str, detail: &str) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let overlay = match doc.get_element_by_id("loading") {
        Some(el) => el,
        None => {
            let Ok(el) = doc.create_element("div") else { return };
            el.set_id("loading");
            if let Some(body) = doc.body() {
                let _ = body.append_child(&el);
            }
            el
        }
    };
    overlay.set_class_name("error");
    let _ = overlay.set_attribute("role", "alert");
    overlay.set_inner_html("");

    let Ok(card) = doc.create_element("div") else { return };
    card.set_class_name("error-card");

    if let Ok(heading) = doc.create_element("div") {
        heading.set_class_name("error-title");
        heading.set_text_content(Some(title));
        let _ = card.append_child(&heading);
    }
    if let Ok(pre) = doc.create_element("pre") {
        pre.set_class_name("error-detail");
        pre.set_text_content(Some(detail));
        let _ = card.append_child(&pre);
    }
    if let Ok(btn) = doc.create_element("button") {
        btn.set_class_name("reload-btn");
        let _ = btn.set_attribute("type", "button");
        let _ = btn.set_attribute("onclick", "window.location.reload()");
        btn.set_text_content(Some("Reload page"));
        let _ = card.append_child(&btn);
    }
    let _ = overlay.append_child(&card);
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast as _;

    std::panic::set_hook(Box::new(|info| {
        show_fatal_banner(
            "OpenMultiPhysics Web encountered an unexpected error.",
            &format!("{info}\n\nReload the page to recover. Check the browser console for details."),
        );
    }));

    wasm_bindgen_futures::spawn_local(async {
        let Some(canvas) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("omp_canvas"))
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        else {
            show_fatal_banner(
                "Missing canvas element",
                "index.html requires <canvas id=\"omp_canvas\">.",
            );
            return;
        };

        let started = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
            )
            .await;

        match started {
            Ok(()) => {
                if let Some(loading) = web_sys::window()
                    .and_then(|w| w.document())
                    .and_then(|d| d.get_element_by_id("loading"))
                {
                    loading.remove();
                }
            }
            Err(e) => {
                show_fatal_banner(
                    "The web front end failed to start (WebGL2 required).",
                    &format!("{e:?}\n\nCheck that WebGL2 is enabled in your browser and reload."),
                );
            }
        }
    });
}
