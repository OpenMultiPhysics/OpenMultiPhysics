@group(0) @binding(1) var<storage, read> img: array<vec4<f32>>;

fn fetch(x: i32, y: i32) -> vec4<f32> {
    return img[u32(y) * u32(bl.size.x) + u32(x)];
}

@fragment
fn fs_buf(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return shade(pos);
}
