@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) tid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = tid.y * groups.x * 256u + tid.x;
    if t >= line_count() { return; }
    let line = line_at(t);
    if p.enabled[line.channel] == 0u {
        for (var i = 0u; i < line.length; i++) {
            let j = line.base + i * line.stride;
            dst[j] = src[j];
        }
        return;
    }
    let k = poles(line.channel);
    var offset = src[line.base];
    var s = vec3(0.0);
    for (var i = 0u; i < line.length; i++) {
        let j = line.base + i * line.stride;
        s = advance(src[j] - offset, s, k);
        dst[j] = s.x + offset;
    }
    offset = dst[line.base + (line.length - 1u) * line.stride];
    s = vec3(0.0);
    for (var i = line.length; i > 0u; i--) {
        let j = line.base + (i - 1u) * line.stride;
        s = advance(dst[j] - offset, s, k);
        dst[j] = s.x + offset;
    }
}
