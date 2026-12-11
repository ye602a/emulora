// Separable Gaussian blur — vertical pass.
// Pairs with `gaussian_blur_h.wgsl`. Reads a column, writes one pixel.

struct Params {
    width: u32,
    height: u32,
    radius: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> kernel_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

fn load_sample(x: u32, offset: i32) -> vec3<f32> {
    let coord = u32(clamp(offset, 0, i32(params.height) - 1));
    let idx = (coord * params.width + x) * 3u;
    return vec3<f32>(input[idx], input[idx + 1u], input[idx + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if x >= params.width || y >= params.height {
        return;
    }

    var sum = kernel_buf[params.radius] * load_sample(x, i32(y));
    for (var d = 1u; d <= params.radius; d++) {
        let left = load_sample(x, i32(y) - i32(d));
        let right = load_sample(x, i32(y) + i32(d));
        sum += kernel_buf[params.radius + d] * (left + right);
    }

    let out_idx = (y * params.width + x) * 3u;
    output[out_idx] = sum.x;
    output[out_idx + 1u] = sum.y;
    output[out_idx + 2u] = sum.z;
}
