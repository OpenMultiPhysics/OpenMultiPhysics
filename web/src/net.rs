//! HTTP and file helpers with one interface for the browser (fetch / Blob download / file input through
//! rfd) and the native build (ureq on a worker thread / rfd save dialog).
//! Every call returns at once and delivers its result through a callback, which should push the result
//! into a channel and call `Context::request_repaint`.

pub type Reply = Result<Vec<u8>, String>;

static TOKEN: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Bearer token sent with every request (omp-server `--token`); empty for none.
pub fn set_token(t: &str) {
    if let Ok(mut g) = TOKEN.lock() {
        *g = t.trim().to_owned();
    }
}
fn token() -> Option<String> {
    TOKEN.lock().ok().map(|g| g.clone()).filter(|t| !t.is_empty())
}

/// Percent-encodes a query value or path segment.
pub fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Default server base URL: the page origin in the browser (omp-server serves this app), a local server natively.
pub fn default_base() -> String {
    #[cfg(target_arch = "wasm32")]
    {
        web_sys::window().and_then(|w| w.location().origin().ok()).unwrap_or_default()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        "http://127.0.0.1:8080".to_owned()
    }
}

// ---------------------------------------------------------------- browser

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::Reply;
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::JsFuture;

    fn js_err(e: JsValue) -> String {
        e.as_string()
            .or_else(|| js_sys::Reflect::get(&e, &"message".into()).ok().and_then(|m| m.as_string()))
            .unwrap_or_else(|| "network error".to_owned())
    }

    async fn fetch(method: &str, url: &str, body: Option<String>) -> Reply {
        let win = web_sys::window().ok_or("no window")?;
        let init = web_sys::RequestInit::new();
        init.set_method(method);
        let headers = js_sys::Object::new();
        if let Some(t) = super::token() {
            js_sys::Reflect::set(&headers, &"Authorization".into(), &format!("Bearer {t}").into()).map_err(js_err)?;
        }
        if let Some(b) = body {
            js_sys::Reflect::set(&headers, &"Content-Type".into(), &"application/json".into()).map_err(js_err)?;
            init.set_body(&JsValue::from_str(&b));
        }
        init.set_headers(&headers);
        let resp = JsFuture::from(win.fetch_with_str_and_init(url, &init)).await.map_err(js_err)?;
        let resp: web_sys::Response = resp.dyn_into().map_err(|_| "unexpected fetch result".to_owned())?;
        let buf = JsFuture::from(resp.array_buffer().map_err(js_err)?).await.map_err(js_err)?;
        let bytes = js_sys::Uint8Array::new(&buf).to_vec();
        if resp.ok() { Ok(bytes) } else { Err(super::http_error(resp.status(), &bytes)) }
    }

    pub fn request(method: &'static str, url: String, body: Option<String>, cb: impl FnOnce(Reply) + Send + 'static) {
        wasm_bindgen_futures::spawn_local(async move { cb(fetch(method, &url, body).await) });
    }

    pub fn pick_file(exts: &'static [&'static str], cb: impl FnOnce(Option<(String, Vec<u8>)>) + Send + 'static) {
        wasm_bindgen_futures::spawn_local(async move {
            let h = rfd::AsyncFileDialog::new().add_filter("model", exts).pick_file().await;
            match h {
                Some(h) => {
                    let data = h.read().await;
                    cb(Some((h.file_name(), data)));
                }
                None => cb(None),
            }
        });
    }

    /// Starts a browser download of `data` as `name`.
    /// Appends the anchor to `document.body`, clicks it, removes it, and defers
    /// `URL.revokeObjectURL` so Firefox and Safari complete the download cleanly.
    pub fn save_bytes(name: &str, mime: &str, data: &[u8]) -> Result<String, String> {
        let parts = js_sys::Array::new();
        parts.push(&js_sys::Uint8Array::from(data));
        let bag = web_sys::BlobPropertyBag::new();
        bag.set_type(mime);
        let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &bag).map_err(js_err)?;
        let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(js_err)?;
        let win = web_sys::window().ok_or("no window")?;
        let doc = win.document().ok_or("no document")?;
        let a: web_sys::HtmlAnchorElement =
            doc.create_element("a").map_err(js_err)?.dyn_into().map_err(|_| "anchor".to_owned())?;
        a.set_href(&url);
        a.set_download(name);
        let _ = a.set_attribute("style", "display:none");
        if let Some(body) = doc.body() {
            let _ = body.append_child(&a);
        }
        a.click();
        a.remove();
        let url_to_revoke = url.clone();
        let revoke = wasm_bindgen::closure::Closure::<dyn FnMut()>::once_into_js(move || {
            let _ = web_sys::Url::revoke_object_url(&url_to_revoke);
        });
        let scheduled = revoke
            .dyn_ref::<js_sys::Function>()
            .and_then(|f| win.set_timeout_with_callback_and_timeout_and_arguments_0(f, 1000).ok())
            .is_some();
        if !scheduled {
            let _ = web_sys::Url::revoke_object_url(&url);
        }
        Ok(format!("Downloading {name}"))
    }
}

// ---------------------------------------------------------------- native

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::Reply;

    fn call(method: &str, url: &str, body: Option<String>) -> Reply {
        // error statuses are read like any answer so the server's JSON message reaches the user
        let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder().http_status_as_error(false).build());
        let auth = super::token().map(|t| format!("Bearer {t}"));
        let result = match method {
            "GET" | "DELETE" => {
                let mut rb = if method == "GET" { agent.get(url) } else { agent.delete(url) };
                if let Some(a) = &auth {
                    rb = rb.header("Authorization", a);
                }
                rb.call()
            }
            "POST" | "PATCH" | "PUT" => {
                let base = match method {
                    "POST" => agent.post(url),
                    "PUT" => agent.put(url),
                    _ => agent.patch(url),
                };
                let mut rb = base.header("Content-Type", "application/json");
                if let Some(a) = &auth {
                    rb = rb.header("Authorization", a);
                }
                rb.send(body.unwrap_or_default())
            }
            m => return Err(format!("unsupported method {m}")),
        };
        match result {
            Ok(mut r) => {
                let status = r.status().as_u16();
                let bytes = r.body_mut().read_to_vec().map_err(|e| e.to_string())?;
                if status < 400 { Ok(bytes) } else { Err(super::http_error(status, &bytes)) }
            }
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn request(method: &'static str, url: String, body: Option<String>, cb: impl FnOnce(Reply) + Send + 'static) {
        std::thread::spawn(move || cb(call(method, &url, body)));
    }

    pub fn pick_file(exts: &'static [&'static str], cb: impl FnOnce(Option<(String, Vec<u8>)>) + Send + 'static) {
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new().add_filter("model", exts).pick_file();
            cb(picked.and_then(|p| {
                let name = p.file_name()?.to_string_lossy().into_owned();
                std::fs::read(&p).ok().map(|d| (name, d))
            }));
        });
    }

    /// Opens a native Save dialog and writes `data` to the chosen path.
    pub fn save_bytes(name: &str, _mime: &str, data: &[u8]) -> Result<String, String> {
        let Some(path) = rfd::FileDialog::new().set_file_name(name).save_file() else {
            return Ok("Save cancelled".to_owned());
        };
        std::fs::write(&path, data)
            .map(|_| format!("Saved {}", path.display()))
            .map_err(|e| format!("Could not save {}: {e}", path.display()))
    }
}

/// Error text for a non-2xx answer: status plus the `error` / `message` field of a JSON body when there is one.
fn http_error(status: u16, body: &[u8]) -> String {
    let detail = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            let e = v.get("error")?;
            e.get("message").or(Some(e)).and_then(|m| m.as_str().map(str::to_owned))
        })
        .unwrap_or_else(|| String::from_utf8_lossy(body).chars().take(200).collect());
    format!("HTTP {status}: {detail}")
}

pub fn get(url: String, cb: impl FnOnce(Reply) + Send + 'static) {
    imp::request("GET", url, None, cb);
}
pub fn post(url: String, body: String, cb: impl FnOnce(Reply) + Send + 'static) {
    imp::request("POST", url, Some(body), cb);
}
pub fn patch(url: String, body: String, cb: impl FnOnce(Reply) + Send + 'static) {
    imp::request("PATCH", url, Some(body), cb);
}
pub fn put(url: String, body: String, cb: impl FnOnce(Reply) + Send + 'static) {
    imp::request("PUT", url, Some(body), cb);
}
pub fn delete(url: String, cb: impl FnOnce(Reply) + Send + 'static) {
    imp::request("DELETE", url, None, cb);
}
/// File picker; `None` when cancelled.
pub fn pick_file(exts: &'static [&'static str], cb: impl FnOnce(Option<(String, Vec<u8>)>) + Send + 'static) {
    imp::pick_file(exts, cb);
}
pub fn save_bytes(name: &str, mime: &str, data: &[u8]) -> Result<String, String> {
    imp::save_bytes(name, mime, data)
}
