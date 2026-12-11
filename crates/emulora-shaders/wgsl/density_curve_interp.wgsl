// Density curve interpolation: log_raw → density_cmy per channel.
//
// Per pixel per channel:
//   t = (log_raw[c] * gamma_inv - log_exp[0]) / step    (uniform-grid lookup)
//   density[c] = lerp(curve[low][c], curve[low+1][c], frac)
//
// Falls back to bisect-style binary search if `uniform_grid == 0`,
// matching numpy `searchsorted(side='right') - 1` semantics.

struct Params {
    width: u32,
    height: u32,
    k: u32,              // number of curve samples
    uniform_grid: u32,   // 1 if log_exposure is uniformly spaced (fast path)
    gamma_inv: vec3<f32>,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> log_raw: array<f32>;        // [H*W*3]
@group(0) @binding(2) var<storage, read> log_exposure: array<f32>;   // [K]
@group(0) @binding(3) var<storage, read> density_curves: array<f32>; // [K*3]
@group(0) @binding(4) var<storage, read_write> output: array<f32>;   // [H*W*3]

@compute @workgroup_size(1024)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel_idx = gid.x;
    let total = params.width * params.height;
    if pixel_idx >= total {
        return;
    }
    let base = pixel_idx * 3u;
    output[base] = interp_channel(log_raw[base], params.gamma_inv.x, 0u, params.k, params.uniform_grid);
    output[base + 1u] = interp_channel(log_raw[base + 1u], params.gamma_inv.y, 1u, params.k, params.uniform_grid);
    output[base + 2u] = interp_channel(log_raw[base + 2u], params.gamma_inv.z, 2u, params.k, params.uniform_grid);
}
