# v0.4 Windows Parity and shared far halation

## Portable grain qualification

The `parity-lab` feature enables DX12 on the already pinned wgpu build.
`WgpuBackend::new_portable_parity` requests exactly the specified native API and
uses standard WGSL. Standalone rendering and the shared-device facade retain
the existing Vulkan SPIR-V path and error contract.

The lab uses the centered real-pole/conjugate-pair factorization from the
[Metal IIR study](METAL_GRAIN_IIR_SPIKE.md). Coefficients are solved in f64.
The shader uses explicit f32 multiply-add for the state updates. Each direction
centers on its physical endpoint. The reverse sweep takes the rounded forward
endpoint. Whole and tiled paths use the same updates, with four words
`(y, u, d, offset)` retained in the existing six-word carry record. The full
pipeline retains horizontal-before-vertical IIR and the legacy FIR activation
and reflection rules. Portable wide IIR supports effective σ from 3 to 260 px
in this lab.

The qualification checks σ = 3, 12, 24, 48, 130 and 260 px, constant and biased
inputs, physical edges, odd extents, one-pixel axes and both axis orders.
The spectrum is computed from real GPU impulse-response readbacks, using a
separable 2-D response and a 48 µm circular aperture with area coverage at
3 and 6 µm/px. It measures weighted power-spectrum L2 error, aperture RMS
and worst error in bands carrying at least 1% of reference power. The f64
recurrence rounds each intermediate plane to f32 as required by the
existing boundary contract. The archived SPIR-V tests and thresholds are
unchanged.

`v04_goldens` also runs the same source, recipes, seed geometry and output
space on both devices. Same-device whole/tile checks use max ≤1 RGB16 code
and seam RMS ≤0.10. Cross-API limits are P99 ≤2 and max ≤8 RGB16 codes, with
P99 pre-grain density error ≤0.0002 D. The incumbent Portra 135 narrow-grain
fixture serves as a diagnostic control and always reports its qualification
status against those bounds. Set `EMULORA_STRICT_PARITY_RELEASE=1` to require
every fixture to pass. Metal is `unverified_on_this_host`.

## Shared far halation prototype

`WgpuBackend::configure_shared_halation(true)` opts in for RGB16 only. The
planner retains apron rendering for small radii and chooses a shared field
for a suitable wide radius when estimated tap work is reduced. It bounds
the global coarse planes to 64 MiB together. It budgets the resident coarse
plane against the former expanded apron when choosing an output tile size.

The prepass evaluates camera optics and exact near scatter, then accumulates
area averages into an aligned device-only coarse field. The last partial
cells average their actual samples. Wide bounces reuse the diffusion FIR
bank, normalized decay weights and the retained per-channel return strengths.
The grid blur adjusts variance for the box and linear reconstruction
footprints. For a large field, finite-apron coarse FIR tiles read from the
global area plane and write into one global filtered plane. Only the filtered
plane survives into output. The GPU reconstruction uses absolute
`u=(x_global+0.5)/stride−0.5` before the linear-exposure halation mix and density.
The field has no CPU readback. Existing camera/enlarger diffusion and
highlight-reduction transfers are reported separately in the internal total.

Shared whole and tiled renders use the same model and are compared at the
existing seam gate. The original full-resolution apron provides an additional
optical and cost reference. Its RGB16 differences from the shared model are
recorded separately. Default recipes continue to use the historical apron.

## Reproduction

Run with Rust 1.99.1. On Windows set `EMULORA_REQUIRE_GPU=1` to require Vulkan
for the retained hardware fixtures. Run the timed benchmark with no other GPU
tests active.

```powershell
cargo +1.99.1 test -p emulora-gpu --features parity-lab --lib portable_poles_dx12_vulkan_against_f64 -- --ignored --nocapture
cargo +1.99.1 test -p emulora-core --features parity-lab --test v04_goldens portable_recipes_dx12_vulkan_parity -- --ignored --nocapture
cargo +1.99.1 test -p emulora-gpu --lib shared_far_bounce_preserves_energy_dc_step_and_tail -- --nocapture
cargo +1.99.1 test -p emulora-core --test tiled_gpu shared_halation_12_and_24_mp_cost_and_seams -- --ignored --nocapture --test-threads=1
```

The cost fixture uses odd 12 MP and 24 MP frames, σ = 52 px, two bounces, and
three timed renders after a warm-up for each route. Peak live and reserved
bytes are sampled from the actual wgpu Vulkan allocator, nominally every
2 ms. The reported figures describe allocator high-water samples for this render. The 24 MP cost gate requires a timing win
with no more than 20% extra peak live allocation. At 12 MP the gate requires
a live-memory reduction and reports the timing trade-off.

## RTX 3060 Ti results

The Vulkan and DX12 devices both reported PCI `0000:26:00.0`, vendor
`10de` and device `2489`. The driver identifiers were Vulkan `617.14`
and DX12 `32.0.16.1714`. Metal was unverified on this host.

### Portable recipes and pole stage

| Recipe | Pre-grain D max / RMSE | DX12/Vulkan RGB16 max / P99 / RMSE | Result |
| --- | ---: | ---: | --- |
| Portra 135 narrow | 3.58e-7 / 6.8e-8 | 72 / 16 / 3.3876177 | Unqualified |
| Portra 135 wide | 3.58e-7 / 6.8e-8 | 1 / 0 / 0.0777253 | Qualified fixture |
| Portra 120 wide | 3.58e-7 / 6.7e-8 | 1 / 1 / 0.1804861 | Qualified fixture |
| Tri-X grade 2 | 2.98e-7 / 7.8e-8 | 1 / 0 / 0.0927104 | Qualified fixture |

All four same-device whole/tile checks produced identical RGB16 codes on
both APIs. In the isolated pole test, both GPUs returned identical samples
across 576 cases and 14,959,296 samples per API. The worst max and RMSE
against f64 were 1.430511475e-6 and 1.170250982e-7. Across both aperture
pitches, worst weighted PSD L2, aperture RMS and occupied-band relative
errors were 4.140337120e-6, 2.327436800e-6 and 9.160056583e-6 respectively.
The full DX12 release gate remains open because of the narrow-grain fixture.
Disabling grain in a diagnostic copy of that recipe reduced its cross-API
maximum difference to 1 RGB16 code (RMSE 0.2160357). The active-grain result
retains the original status and thresholds.

### Shared-field cost on Vulkan

| Frame | Apron p50 | Shared p50 | Apron peak live | Shared peak live | Shared whole/tile seam RMS | Apron/shared model RGB16 max / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4001 × 2999 | 1194.30 ms | 1071.59 ms | 103,088,016 B | 57,194,192 B | 0.00000 | 8 / 0.0964529 |
| 6001 × 3999 | 5033.47 ms | 3058.14 ms | 51,081,760 B | 57,638,656 B | 0.00000 | 5 / 0.0715704 |

The shared whole/tile comparison was bit-for-bit at both sizes, with tile
cores of 768 and 672 px respectively. Both tiled shared runs recorded zero
intermediate CPU readback. The allocator reserved 256 MiB in all four timed
cases. At 24 MP the shared route cut p50 by 39.2% and added 12.8% peak live
allocation. At 12 MP it cut peak live allocation by 44.5%. Nearby 12 MP
timings varied between runs, so the 12 MP gate takes its result from memory.

The first prototype kept all FIR planes global, and 24 MP peak live
allocation rose to 115,407,712 B. Tiling the coarse FIR and using the saved
expanded apron to budget the output core brought the peak to 57,638,656 B.
The coarse field, sample phase and measured output remained identical.

The isolated RGB32F optical test preserved center impulse energy within
3.89e-8 relative error, with unchanged R50 and R90 (67 and 128 px).
The energy fraction past 104 px moved from 0.20910651 to 0.20963756.
The worst constant and step differences were 3.5762787e-7 and
9.5576048e-5 linear exposure respectively.
