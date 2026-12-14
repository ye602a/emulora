//! Single-exposure linear RGB in raster order, independent of the output tile grid.
use crate::{
    OutputError,
    output::{output_channel_count, validate_rgb_image},
};
use emulora_math::image::ImageBuf;

/// A compact RGB32F image split at arbitrary pixel boundaries. Buffers must
/// belong to the rendering device, be unmapped and remain immutable through
/// the render. No row or buffer padding is allowed.
#[derive(Debug)]
pub struct ResidentRgbSource {
    size: [u32; 2],
    buffers: Vec<wgpu::Buffer>,
}

impl ResidentRgbSource {
    pub fn new(size: [u32; 2], buffers: Vec<wgpu::Buffer>) -> Result<Self, OutputError> {
        validate(size, buffers.iter().map(|b| (b.size(), b.usage())))?;
        Ok(Self { size, buffers })
    }

    pub fn dimensions(&self) -> [u32; 2] {
        self.size
    }

    /// Each range is (destination byte offset, source byte offset, byte count).
    /// Row spans are monotone, even when a row crosses several buffers.
    pub(crate) fn copy_ranges(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Buffer,
        ranges: impl IntoIterator<Item = (u64, u64, u64)>,
    ) {
        let mut base = 0;
        let mut buffers = self.buffers.iter();
        let mut buffer = buffers.next().expect("validated RGB source");
        for (mut dst, mut src, mut len) in ranges {
            while len != 0 {
                while src >= base + buffer.size() {
                    base += buffer.size();
                    buffer = buffers.next().expect("range within RGB source");
                }
                let bytes = len.min(base + buffer.size() - src);
                encoder.copy_buffer_to_buffer(buffer, src - base, target, dst, bytes);
                src += bytes;
                dst += bytes;
                len -= bytes;
            }
        }
    }
}

fn validate(
    size: [u32; 2],
    parts: impl IntoIterator<Item = (u64, wgpu::BufferUsages)>,
) -> Result<(), OutputError> {
    let mut remaining = u64::from(output_channel_count(size[0], size[1])?) * 4;
    for (bytes, usage) in parts {
        if bytes == 0
            || !bytes.is_multiple_of(12)
            || bytes > remaining
            || !usage.contains(wgpu::BufferUsages::COPY_SRC)
        {
            return Err(OutputError::InvalidImageData);
        }
        remaining -= bytes;
    }
    if remaining != 0 {
        return Err(OutputError::InvalidImageData);
    }
    Ok(())
}

/// Borrowed scene for one invocation. No ambient input state is installed
/// on the backend, so nested and concurrent renders cannot switch sources.
#[derive(Clone, Copy)]
pub enum SceneInput<'a> {
    Host(&'a ImageBuf),
    Resident(&'a ResidentRgbSource),
}

impl SceneInput<'_> {
    pub fn dimensions(self) -> [u32; 2] {
        match self {
            Self::Host(image) => [image.width, image.height],
            Self::Resident(source) => source.size,
        }
    }

    pub fn validate(self) -> Result<u32, OutputError> {
        match self {
            Self::Host(image) => validate_rgb_image(image),
            Self::Resident(source) => output_channel_count(source.size[0], source.size[1]),
        }
    }
}

/// Source forms accepted by the same-device film consumers.
pub trait FilmSource: private::Sealed {
    fn scene(&self) -> SceneInput<'_>;
}
mod private {
    pub trait Sealed {}
    impl Sealed for super::ImageBuf {}
    impl Sealed for super::SceneInput<'_> {}
}
impl FilmSource for ImageBuf {
    fn scene(&self) -> SceneInput<'_> {
        SceneInput::Host(self)
    }
}
impl FilmSource for SceneInput<'_> {
    fn scene(&self) -> SceneInput<'_> {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_exact_pixel_spans_before_encoding() {
        let src = wgpu::BufferUsages::COPY_SRC;
        assert_eq!(validate([3, 2], [(12, src), (48, src), (12, src)]), Ok(()));
        assert_eq!(validate([0, 2], []), Err(OutputError::EmptyDimensions));
        assert_eq!(
            validate([u32::MAX, 2], []),
            Err(OutputError::ChannelCountOverflow)
        );
        for parts in [
            vec![],
            vec![(0, src), (72, src)],
            vec![(4, src), (68, src)],
            vec![(60, src)],
            vec![(84, src)],
            vec![(72, wgpu::BufferUsages::STORAGE)],
        ] {
            assert_eq!(validate([3, 2], parts), Err(OutputError::InvalidImageData));
        }
    }
}
