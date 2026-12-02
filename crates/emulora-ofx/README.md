# Emulora OpenFX mock contract

`emulora-ofx` builds a `cdylib` with the OpenFX 1.5.1 discovery symbols and a
versioned Emulora Mock Host suite. A host without that suite receives
`kOfxStatErrMissingHostFeature` at Load. This milestone exercises transport and
video semantics before wiring the standard Property, ImageEffect and Parameter
suites and qualifying an installable bundle in Natron, Resolve or Nuke.

The C contract lives in [emulora_ofx_mock.h](include/emulora_ofx_mock.h).
Create an instance with the Emulora data directory, and keep the host pointer
and suites alive until Unload. Drain renders before Destroy or Unload. On
Render, `acquire_render` supplies an immutable frame/parameter snapshot for that
host time, with a live image lease. A successful acquisition always pairs with
one release. Concurrent calls may share an instance and source, with disjoint
destinations. The caller owns the lifetimes and validity of the allocations
declared in each view.

- Views contain native-endian, linear sRGB RGBA float32. A signed byte stride
  can be non-tight and negative. The first pixel is the sample at the minimum
  x and y in the supplied view. The offset is relative to the allocation.
- The source view must include the complete Source RoD in absolute pixel
  coordinates. The transport renders that full source through the CPU film
  chain and writes only the intersection of render window, output bounds and
  Source RoD. Full-frame recomputation keeps unordered/repeated tiles correct
  without assuming that different calls share immutable source pixels.
- Render data uses a native-resolution progressive view. The host supplies the
  film-plane coordinates of the RoD origin. The offset from that origin
  identifies the same grain sample across tile partitions. Proxy scale and
  interlaced fields require a subsequent host adapter.
- Straight and premultiplied alpha are explicit. The bridge preserves alpha,
  unpremultiplies visible input when requested and repremultiplies output.
  Zero-alpha RGB cannot contribute to film exposure. Source is staged before
  stores so an input view may alias its output.
- The host supplies frame time in frame units and a clip/roll seed. Frozen
  grain uses a fixed key, Independent uses the floored frame, Correlated
  interpolates adjacent nodes at the specified frame spacing with a smooth
  weight and unit-variance normalization. Negative and fractional frame
  times work without rendering previous frames. This opt-in residual is
  applied at developed density. The v0.3 still grain model and physical
  stock calibration remain separate.
- Cancellation returns `kOfxStatFailed` and leaves destination untouched if
  observed before output commit. The synchronous CPU film computation checks
  the host again after it returns. Invalid format, geometry and acquisition
  errors have separate statuses. Unexpected Rust unwind maps to Failed.

## Tests

`cargo test -p emulora-ofx --test mock_host` uses synthetic frames through the
callback ABI. The Windows C smoke test checks pointer layout and calls a real
DLL using the [upstream 1.5.1 SDK header](https://github.com/AcademySoftwareFoundation/openfx/blob/OFX_Release_1.5.1/include/ofxCore.h).
From the workspace root in an MSVC developer shell, set `SDK_INCLUDE` to that
header's directory and run the following commands.

```cmd
cargo build -p emulora-ofx
cl /nologo /I"%SDK_INCLUDE%" /Icrates\emulora-ofx\include /Fotarget\abi_layout.obj /Fetarget\abi_layout.exe crates\emulora-ofx\tests\abi_layout.c kernel32.lib
target\abi_layout.exe target\debug\emulora_ofx.dll data
```

OpenFX core declarations are adapted from SDK 1.5.1. The applicable
[BSD-3-Clause notice](OPENFX-LICENSE.md) is included alongside the mock adapter.
