//! GPU-only RGB32F pages for materialized film density and grain intermediates.
use super::*;
use tiled::Rect;
use wgpu::util::DeviceExt;

pub(super) struct GpuPages {
    pub(super) region: Rect,
    pub(super) side: u32,
    grid: [u32; 2],
    pages: Vec<(Rect, wgpu::Buffer)>,
}

impl GpuPages {
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device, canvas: [u32; 2], side: u32) -> Self {
        Self::in_region(
            device,
            Rect {
                origin: [0, 0],
                size: canvas,
            },
            side,
        )
    }

    pub(super) fn in_region(device: &wgpu::Device, region: Rect, side: u32) -> Self {
        let pages = tiled::tiles(region.size, side)
            .map(|mut rect| {
                for axis in 0..2 {
                    rect.origin[axis] += region.origin[axis];
                }
                (
                    rect,
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("tiled_grain_page"),
                        size: rect.samples() as u64 * 4,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                )
            })
            .collect();
        Self {
            region,
            side,
            grid: region.size.map(|v| v.div_ceil(side)),
            pages,
        }
    }

    pub(super) fn grid(&self) -> [u32; 2] {
        self.grid
    }

    pub(super) fn page(&self, [x, y]: [u32; 2]) -> &(Rect, wgpu::Buffer) {
        &self.pages[(y * self.grid[0] + x) as usize]
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &(Rect, wgpu::Buffer)> {
        self.pages.iter()
    }

    // The external buffer may cover a larger rectangle (a tile core and halo).
    // Only 'area' is transferred. Both sides use global raster coordinates.
    pub(super) fn write(
        &self,
        backend: &WgpuBackend,
        encoder: &mut wgpu::CommandEncoder,
        source: (&wgpu::Buffer, Rect),
        area: Rect,
    ) {
        self.for_intersections(area, |page, rect, overlap| {
            copy_rgb(backend, encoder, source, (page, rect), overlap);
        });
    }

    pub(super) fn read(
        &self,
        backend: &WgpuBackend,
        encoder: &mut wgpu::CommandEncoder,
        target: (&wgpu::Buffer, Rect),
    ) {
        self.for_intersections(target.1, |page, rect, overlap| {
            copy_rgb(backend, encoder, (page, rect), target, overlap);
        });
    }

    fn for_intersections(&self, area: Rect, mut visit: impl FnMut(&wgpu::Buffer, Rect, Rect)) {
        let Some(area) = area.intersection(self.region) else {
            return;
        };
        let [x, y] = std::array::from_fn(|a| (area.origin[a] - self.region.origin[a]) / self.side);
        let [end_x, end_y] =
            std::array::from_fn(|a| (area.end()[a] - self.region.origin[a]).div_ceil(self.side));
        for row in y..end_y {
            for col in x..end_x {
                let (rect, page) = self.page([col, row]);
                let origin = std::array::from_fn(|a| area.origin[a].max(rect.origin[a]));
                let size = std::array::from_fn(|a| area.end()[a].min(rect.end()[a]) - origin[a]);
                visit(page, *rect, Rect { origin, size });
            }
        }
    }
}

pub(super) fn copy_rgb(
    backend: &WgpuBackend,
    encoder: &mut wgpu::CommandEncoder,
    (source, from): (&wgpu::Buffer, Rect),
    (target, to): (&wgpu::Buffer, Rect),
    area: Rect,
) {
    const SHADER: &str = include_str!("../../emulora-shaders/wgsl/copy_rgb_rect.wgsl");
    let shader = backend.cached_pipeline(
        SHADER,
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let offset =
        |r: Rect| 3 * ((area.origin[1] - r.origin[1]) * r.size[0] + area.origin[0] - r.origin[0]);
    let params = [
        offset(from),
        offset(to),
        from.size[0] * 3,
        to.size[0] * 3,
        area.size[0],
        area.size[1],
        0,
        0,
    ];
    let uniform = backend
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("copy_rgb_rect"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bind_group = backend
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("copy_rgb_rect"),
            layout: &shader.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.as_entire_binding(),
                },
            ],
        });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("copy_rgb_rect"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&shader.pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.dispatch_workgroups(area.size[0].div_ceil(16), area.size[1].div_ceil(16), 1);
}
