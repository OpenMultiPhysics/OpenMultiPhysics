//! Small wgpu helpers of the renderer: buffer creation, upload and blocking readback.

use super::device::RenderDevice;
use std::sync::mpsc;
use std::time::Duration;

/// A buffer of `size` bytes (rounded up to 4, at least 16).
pub fn buffer_empty(rd: &RenderDevice, label: &str, usage: wgpu::BufferUsages, size: u64) -> wgpu::Buffer {
    rd.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).next_multiple_of(4),
        usage,
        mapped_at_creation: false,
    })
}

/// A buffer holding `bytes` (`COPY_DST` is added to `usage`).
pub fn buffer_with(rd: &RenderDevice, label: &str, usage: wgpu::BufferUsages, bytes: &[u8]) -> wgpu::Buffer {
    let buf = buffer_empty(rd, label, usage | wgpu::BufferUsages::COPY_DST, bytes.len() as u64);
    if !bytes.is_empty() {
        rd.queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

/// Copies `bytes` bytes of `src` to the host (blocks until the GPU is done).
pub fn read_buffer(rd: &RenderDevice, src: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, String> {
    let staging =
        buffer_empty(rd, "omp-render readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, bytes);
    let mut enc =
        rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("omp-render readback") });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes.next_multiple_of(4));
    rd.queue.submit([enc.finish()]);
    let slice = staging.slice(..bytes);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    rd.wait_timeout(Duration::from_secs(30))?;
    let mapped = match rx.try_recv() {
        Ok(r) => r,
        Err(mpsc::TryRecvError::Empty) => {
            let _ = rd.device.poll(wgpu::PollType::Poll);
            rx.recv_timeout(Duration::from_secs(2)).map_err(|e| format!("map callback timed out: {e}"))?
        }
        Err(mpsc::TryRecvError::Disconnected) => return Err("map callback lost: channel disconnected".to_string()),
    };
    mapped.map_err(|e| format!("map_async: {e}"))?;
    let out = {
        let view = slice.get_mapped_range().map_err(|e| format!("get_mapped_range: {e}"))?;
        view.to_vec()
    };
    staging.unmap();
    Ok(out)
}

/// Runs `f` inside validation + internal error scopes and returns the first error (shader and pipeline creation).
pub fn with_error_scopes<T>(rd: &RenderDevice, f: impl FnOnce() -> T) -> Result<T, String> {
    let validation = rd.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = rd.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let out = f();
    let e_int = pollster::block_on(internal.pop());
    let e_val = pollster::block_on(validation.pop());
    match e_val.or(e_int) {
        Some(e) => Err(e.to_string()),
        None => Ok(out),
    }
}

/// A bind group layout entry for a buffer of binding type `ty` (no dynamic offset, no minimum size).
pub fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

/// A uniform buffer layout entry.
pub fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    buffer_entry(binding, visibility, wgpu::BufferBindingType::Uniform)
}

/// A storage buffer layout entry (read-only or read-write).
pub fn storage_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    buffer_entry(binding, visibility, wgpu::BufferBindingType::Storage { read_only })
}

/// A single-sampled float texture layout entry of view dimension `dimension`.
pub fn float_texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    filterable: bool,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}
