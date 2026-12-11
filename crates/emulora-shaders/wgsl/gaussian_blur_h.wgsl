// Separable Gaussian blur — horizontal pass.
//
// Each thread reads `2*radius+1` samples from a row of the input image and
// writes the convolved value to the output. Boundary handling clamps indices.
//
// Pair this with `gaussian_blur_v.wgsl` for the full 2D blur. Kernel weights
// are pre-computed on CPU (see `gaussian_kernel` in emulora-math).

struct Params {
    width: u32,
    height: u32,
    radius: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;   // [H*W*3]
@group(0) @binding(2) var<storage, read> kernel_buf: array<f32>;  // [2*radius+1]
@group(0) @binding(3) var<storage, read_write> output: array<f32>; // [H*W*3]

fn load_sample(y: u32, offset: i32) -> vec3<f32> {
    let coord = u32(clamp(offset, 0, i32(params.width) - 1));
    let idx = (y * params.width + coord) * 3u;
    return vec3<f32>(input[idx], input[idx + 1u], input[idx + 2u]);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if x >= params.width || y >= params.height {
        return;
    }

    var sum = kernel_buf[params.radius] * load_sample(y, i32(x));
    for (var d = 1u; d <= params.radius; d++) {
        let left = load_sample(y, i32(x) - i32(d));
        let right = load_sample(y, i32(x) + i32(d));
        sum += kernel_buf[params.radius + d] * (left + right);
    }

    let out_idx = (y * params.width + x) * 3u;
    output[out_idx] = sum.x;
    output[out_idx + 1u] = sum.y;
    output[out_idx + 2u] = sum.z;
}
