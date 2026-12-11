fn interp_channel(xq: f32, gamma_inv_c: f32, channel: u32, k: u32, uniform_grid: u32) -> f32 {
    if k == 0u {
        return 0.0;
    }
    // First and last x-axis values for this channel.
    let xa0 = log_exposure[0] * gamma_inv_c;
    let xa_last = log_exposure[k - 1u] * gamma_inv_c;

    // Endpoint clamps — matches Python `fast_interp` behavior.
    if xq <= xa0 {
        return density_curves[0u * 3u + channel];
    }
    if xq >= xa_last {
        return density_curves[(k - 1u) * 3u + channel];
    }

    if uniform_grid != 0u {
        // Uniform grid fast path — direct index computation.
        let step = (xa_last - xa0) / f32(k - 1u);
        let t = (xq - xa0) / step;
        let i = u32(floor(t));
        let frac = t - f32(i);
        let y0 = density_curves[i * 3u + channel];
        let y1 = density_curves[(i + 1u) * 3u + channel];
        return y0 + frac * (y1 - y0);
    }

    // Bisect — numpy searchsorted(side='right') - 1.
    var lo = 0u;
    var hi = k;
    loop {
        if lo + 1u >= hi { break; }
        let mid = (lo + hi) / 2u;
        let xa_mid = log_exposure[mid] * gamma_inv_c;
        if xa_mid <= xq {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let xa_lo = log_exposure[lo] * gamma_inv_c;
    let xa_hi = log_exposure[lo + 1u] * gamma_inv_c;
    let dx = xa_hi - xa_lo;
    let frac = select(0.0, (xq - xa_lo) / dx, dx != 0.0);
    let y0 = density_curves[lo * 3u + channel];
    let y1 = density_curves[(lo + 1u) * 3u + channel];
    return y0 + frac * (y1 - y0);
}
