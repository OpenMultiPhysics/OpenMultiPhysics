@group(0) @binding(1) var img: texture_2d<f32>;

fn fetch(x: i32, y: i32) -> vec4<f32> {
    return textureLoad(img, vec2<i32>(x, y), 0);
}

@fragment
fn fs_tex(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return shade(pos);
}
