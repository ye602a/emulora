// Centered real pole + conjugate pair. A direction starts with a constant
// edge extension, including the rounded forward endpoint for the reverse pass.
struct Params { shape: vec4<u32>, enabled: vec4<u32> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> coeff: array<vec2<f32>>;

struct Line { base: u32, stride: u32, length: u32, channel: u32 }

fn line_count() -> u32 {
    return select(p.shape.y, p.shape.x, p.shape.z == 0u) * 3u;
}

fn line_at(t: u32) -> Line {
    let v = p.shape.z == 0u;
    let c = t % 3u;
    let line = t / 3u;
    return Line(
        select(line * p.shape.x * 3u + c, line * 3u + c, v),
        select(3u, p.shape.x * 3u, v),
        select(p.shape.x, p.shape.y, v), c);
}

fn poles(ch: u32) -> vec3<f32> {
    let k = ch * 4u;
    return vec3(coeff[k].x, coeff[k+1u].x, coeff[k+2u].x);
}

// Explicit fma for the three recurrence updates coordinates both lowerings.
fn advance(x: f32, s: vec3<f32>, k: vec3<f32>) -> vec3<f32> {
    let u = fma(k.x, x - s.y, s.y);
    let d = fma(k.z, u - s.x, k.y * s.z);
    return vec3(s.x + d, u, d);
}
