struct Params {
    shape: vec4<u32>, // output width/height, full grid width/height
    origin_stride: vec4<u32>,
    amount: vec4<f32>,
    normalization: vec4<f32>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> grid: array<f32>;
@group(0) @binding(2) var<storage, read_write> exposure: array<f32>;

fn load_grid(ij: vec2<u32>, c: u32) -> f32 {
    return grid[(ij.y * p.shape.z + ij.x) * 3u + c];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.shape.xy) { return; }
    let hi = p.shape.zw - vec2(1u);
    let pixel = id.xy + p.origin_stride.xy;
    let xy = clamp((vec2<f32>(pixel) + vec2(0.5)) / f32(p.origin_stride.z) - vec2(0.5),
                   vec2(0.0), vec2<f32>(hi));
    let lo = vec2<u32>(floor(xy));
    let next = min(lo + vec2(1u), hi);
    let t = fract(xy);
    let o = (id.y * p.shape.x + id.x) * 3u;
    for (var c = 0u; c < 3u; c++) {
        let a = mix(load_grid(lo, c), load_grid(vec2(next.x, lo.y), c), t.x);
        let b = mix(load_grid(vec2(lo.x, next.y), c), load_grid(next, c), t.x);
        let halo = mix(a, b, t.y);
        exposure[o + c] = (exposure[o + c] + p.amount[c] * halo) * p.normalization[c];
    }
}
