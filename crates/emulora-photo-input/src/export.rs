use std::{borrow::Cow, io::BufWriter, path::Path};

use anyhow::{Context, Result, bail};
use image::{ExtendedColorType, ImageEncoder, codecs};
use tiff::{
    encoder::{TiffEncoder, TiffValue, colortype::RGB16},
    tags::{Tag, Type},
};

use crate::PhotoColor;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PhotoFormat {
    Png,
    Jpeg,
    Tiff,
}

pub enum PhotoPixels<'a> {
    Rgb8(&'a [u8]),
    Rgb16(&'a [u16]),
}

impl PhotoFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let extension = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match extension.as_str() {
            "png" => Ok(Self::Png),
            "jpg" | "jpeg" => Ok(Self::Jpeg),
            "tif" | "tiff" => Ok(Self::Tiff),
            _ => bail!("unsupported output format: .{extension} (supported: tiff, png, jpg)"),
        }
    }

    /// Write interleaved RGB8, or RGB16 for TIFF. Callers
    /// keep their existing float-to-integer rounding before entering the encoder.
    pub fn write(
        self,
        path: &Path,
        color: PhotoColor,
        width: u32,
        height: u32,
        pixels: PhotoPixels<'_>,
    ) -> Result<()> {
        let profile = color.icc_profile()?;
        let mut file = BufWriter::new(
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
        );
        let size = [width, height];
        let encoded = match (self, pixels) {
            (Self::Png, PhotoPixels::Rgb8(bytes)) => write_tagged(
                codecs::png::PngEncoder::new(&mut file),
                profile,
                bytes,
                size,
            ),
            (Self::Jpeg, PhotoPixels::Rgb8(bytes)) => write_tagged(
                codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 95),
                profile,
                bytes,
                size,
            ),
            (Self::Tiff, PhotoPixels::Rgb16(codes)) => (|| -> Result<()> {
                let mut tiff = TiffEncoder::new(&mut file)?;
                let mut image = tiff.new_image::<RGB16>(width, height)?;
                image
                    .encoder()
                    .write_tag(Tag::IccProfile, TiffIcc(&profile))?;
                image.write_data(codes)?;
                Ok(())
            })(),
            _ => bail!("PNG and JPEG require RGB8, and TIFF requires RGB16"),
        };
        encoded.with_context(|| format!("writing {}", path.display()))?;
        use std::io::Write as _;
        file.flush()
            .with_context(|| format!("flushing {}", path.display()))
    }
}

fn write_tagged(
    mut encoder: impl ImageEncoder,
    profile: Vec<u8>,
    bytes: &[u8],
    [width, height]: [u32; 2],
) -> Result<()> {
    encoder.set_icc_profile(profile)?;
    encoder.write_image(bytes, width, height, ExtendedColorType::Rgb8)?;
    Ok(())
}

// ICC profile embedding technical note: TIFF tag 34675 uses type UNDEFINED.
struct TiffIcc<'a>(&'a [u8]);

impl TiffValue for TiffIcc<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::UNDEFINED;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.0)
    }
}
