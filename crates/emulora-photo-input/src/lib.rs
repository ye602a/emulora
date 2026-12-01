//! File input shared by the standalone photo CLI and GUI.
use anyhow::{Context, Result, bail};
use emulora_math::{
    colorspace::RgbColorSpace,
    image::ImageBuf,
    precision::{Scalar, TransferFunction, from_f32, from_f32_vec},
};
use image::ImageDecoder;
use rayon::prelude::*;
use std::io::{BufRead, BufReader, Seek};
use std::path::Path;

mod color;
pub use color::PhotoColor;
mod export;
pub use export::{PhotoFormat, PhotoPixels};

pub const RAW_EXTENSIONS: &[&str] = &[
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "srw",
    "x3f", "iiq", "3fr", "crw", "rwl", "mrw", "mef", "kdc", "ari", "bay", "dcr", "drf", "erf",
    "fff", "k25", "mos", "ptx",
];
pub const RASTER_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "tif", "tiff"];

pub enum InputPrimaries {
    Srgb,
    Tagged(RgbColorSpace),
    /// TIFF samples retain the linear primaries declared by the caller.
    FromRecipe,
}

impl InputPrimaries {
    pub fn color_space(&self) -> Option<RgbColorSpace> {
        match *self {
            Self::Srgb => Some(RgbColorSpace::Srgb),
            Self::Tagged(space) => Some(space),
            Self::FromRecipe => None,
        }
    }
}

pub struct PhotoInput {
    pub pixels: ImageBuf,
    pub primaries: InputPrimaries,
}

pub fn load_photo(path: &Path) -> Result<PhotoInput> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if RAW_EXTENSIONS.contains(&ext.as_str()) {
        return Ok(PhotoInput {
            pixels: load_raw(path)?,
            primaries: InputPrimaries::Srgb,
        });
    }
    if !RASTER_EXTENSIONS.contains(&ext.as_str()) {
        bail!("unsupported photo input: {}", path.display());
    }
    let mut reader = image::ImageReader::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .with_guessed_format()?;
    let format = match reader.format() {
        Some(
            format
            @ (image::ImageFormat::Jpeg | image::ImageFormat::Png | image::ImageFormat::Tiff),
        ) => format,
        _ => bail!("expected a JPEG, PNG or TIFF image: {}", path.display()),
    };
    if format == image::ImageFormat::Png {
        return load_png(reader.into_inner())
            .with_context(|| format!("decoding PNG color and samples in {}", path.display()));
    }
    // Full-resolution float TIFFs can exceed image's default 512 MiB cap.
    reader.no_limits();
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("opening raster decoder for {}", path.display()))?;
    let tagged = if format == image::ImageFormat::Tiff {
        tiff_color(BufReader::new(std::fs::File::open(path)?))
    } else {
        decoder
            .icc_profile()
            .map_err(Into::into)
            .and_then(|icc| icc.as_deref().map(color::identify_icc).transpose())
    }
    .with_context(|| format!("interpreting color in {}", path.display()))?;
    let (primaries, transfer) = match tagged {
        Some(color) => (InputPrimaries::Tagged(color.space), color.transfer),
        None if format == image::ImageFormat::Tiff => {
            (InputPrimaries::FromRecipe, TransferFunction::Linear)
        }
        None => (InputPrimaries::Srgb, TransferFunction::Srgb),
    };
    let image = image::DynamicImage::from_decoder(decoder)
        .with_context(|| format!("decoding {}", path.display()))?;
    let width = image.width();
    let height = image.height();
    let data = match image {
        image::DynamicImage::ImageRgb8(rgb) => {
            let codes = decode_rgb8_codes(transfer);
            rgb.into_raw()
                .into_par_iter()
                .map(|v| codes[usize::from(v)])
                .collect()
        }
        image::DynamicImage::ImageRgb16(rgb) => rgb
            .into_raw()
            .into_par_iter()
            .map(|v| transfer.decode(from_f32(v as f32 / 65535.0)))
            .collect(),
        image => {
            let samples = image.into_rgb32f().into_raw();
            if transfer == TransferFunction::Linear {
                from_f32_vec(samples)
            } else {
                samples
                    .into_par_iter()
                    .map(|v| transfer.decode(from_f32(v)))
                    .collect()
            }
        }
    };
    Ok(PhotoInput {
        pixels: ImageBuf::from_data(width, height, data),
        primaries,
    })
}

fn tiff_color(input: impl BufRead + Seek) -> Result<Option<PhotoColor>> {
    use tiff::tags::{Tag, Type, ValueBuffer};
    let mut decoder = tiff::decoder::Decoder::new(input)?;
    let mut profile = ValueBuffer::empty(Type::UNDEFINED);
    if decoder
        .image_ifd()
        .find_tag_buf(Tag::IccProfile, &mut profile)?
        .is_none()
    {
        return Ok(None);
    }
    // Accept BYTE tags also written by older encoders, including image 0.25.
    if !matches!(profile.data_type(), Type::UNDEFINED | Type::BYTE) {
        bail!(
            "invalid TIFF ICC profile tag type {:?}",
            profile.data_type()
        );
    }
    color::identify_icc(profile.as_bytes()).map(Some)
}

fn load_png(input: impl BufRead + Seek) -> Result<PhotoInput> {
    // Read color metadata and pixels through the same decoder. EXPAND
    // preserves 16-bit samples and resolves palettes and transparent keys.
    let mut decoder = png::Decoder::new_with_limits(input, png::Limits { bytes: usize::MAX });
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info()?;
    let tagged = png_color(reader.info())?;
    let (primaries, transfer) = tagged
        .map_or((InputPrimaries::Srgb, TransferFunction::Srgb), |c| {
            (InputPrimaries::Tagged(c.space), c.transfer)
        });
    let mut samples = vec![
        0;
        reader
            .output_buffer_size()
            .context("PNG image is too large")?
    ];
    let frame = reader.next_frame(&mut samples)?;
    let samples = &samples[..frame.buffer_size()];
    let channels = frame.color_type.samples();
    let data = match frame.bit_depth {
        png::BitDepth::Eight => {
            let codes = decode_rgb8_codes(transfer);
            if channels == 3 {
                samples.par_iter().map(|&v| codes[usize::from(v)]).collect()
            } else {
                png_rgb(samples, channels, 1, |p, c| codes[usize::from(p[c])])
            }
        }
        png::BitDepth::Sixteen => png_rgb(samples, channels, 2, |p, c| {
            let v = u16::from_be_bytes([p[2 * c], p[2 * c + 1]]);
            transfer.decode(from_f32(v as f32 / 65535.0))
        }),
        _ => bail!("PNG decoder returned unexpanded samples"),
    };
    Ok(PhotoInput {
        pixels: ImageBuf::from_data(frame.width, frame.height, data),
        primaries,
    })
}

// Each input code has exactly one decoded value. Compute it once per photo.
fn decode_rgb8_codes(transfer: TransferFunction) -> [Scalar; 256] {
    std::array::from_fn(|v| transfer.decode(from_f32(v as f32 / 255.0)))
}

fn png_rgb(
    samples: &[u8],
    channels: usize,
    sample_bytes: usize,
    decode: impl Fn(&[u8], usize) -> Scalar + Sync,
) -> Vec<Scalar> {
    let pixels: Vec<_> = samples
        .par_chunks_exact(channels * sample_bytes)
        .map(|p| {
            let red = decode(p, 0);
            if channels <= 2 {
                [red; 3]
            } else {
                [red, decode(p, 1), decode(p, 2)]
            }
        })
        .collect();
    pixels.into_flattened()
}

fn png_color(info: &png::Info<'_>) -> Result<Option<PhotoColor>> {
    // PNG Third Edition prioritizes cICP, then iCCP, sRGB, and cHRM/gAMA.
    if let Some(cicp) = info.coding_independent_code_points {
        let space = match cicp.color_primaries {
            1 => RgbColorSpace::Srgb,
            9 => RgbColorSpace::Rec2020,
            12 => RgbColorSpace::DisplayP3,
            _ => bail!("unsupported PNG cICP primaries {}", cicp.color_primaries),
        };
        let transfer = match cicp.transfer_function {
            8 => TransferFunction::Linear,
            13 => TransferFunction::Srgb,
            14 | 15 => TransferFunction::Rec2020,
            _ => bail!("unsupported PNG cICP transfer {}", cicp.transfer_function),
        };
        if cicp.matrix_coefficients != 0 || !cicp.is_video_full_range_image {
            bail!("PNG cICP requires full-range RGB samples");
        }
        return Ok(Some(PhotoColor { space, transfer }));
    }
    if let Some(icc) = info.icc_profile.as_deref() {
        return color::identify_icc(icc).map(Some);
    }
    if info.srgb.is_none() {
        if let Some(chroma) = info.chrm_chunk {
            let srgb = png::SourceChromaticities::new(
                (0.3127, 0.329),
                (0.64, 0.33),
                (0.30, 0.60),
                (0.15, 0.06),
            );
            let coords = |c: png::SourceChromaticities| [c.white, c.red, c.green, c.blue];
            if !coords(chroma)
                .into_iter()
                .zip(coords(srgb))
                .all(|((x, y), (sx, sy))| {
                    x.into_scaled().abs_diff(sx.into_scaled()) <= 10
                        && y.into_scaled().abs_diff(sy.into_scaled()) <= 10
                })
            {
                bail!("PNG chromaticities require a supported embedded ICC or cICP tag");
            }
        }
        if let Some(gamma) = info.gama_chunk {
            if gamma.into_scaled() == 100_000 {
                return Ok(Some(PhotoColor {
                    space: RgbColorSpace::Srgb,
                    transfer: TransferFunction::Linear,
                }));
            }
            if !(45_000..=46_000).contains(&gamma.into_scaled()) {
                bail!("PNG gamma requires a supported embedded ICC or cICP tag");
            }
        }
    }
    Ok(None)
}

/// Develop into linear sRGB, keeping the standalone rawler settings.
pub fn load_raw(path: &Path) -> Result<ImageBuf> {
    use rawler::{
        decode_file,
        imgop::develop::{ProcessingStep, RawDevelop},
    };
    let raw = decode_file(path).map_err(|e| anyhow::anyhow!("RAW decode failed: {e:?}"))?;
    let mut dev = RawDevelop::default();
    // Drop the sRGB gamma step — we want linear sRGB primaries; the
    // Emulora's pipeline applies its own sRGB OETF at the very end.
    dev.steps.retain(|s| !matches!(s, ProcessingStep::SRgb));
    let intermediate = dev
        .develop_intermediate(&raw)
        .map_err(|e| anyhow::anyhow!("RAW develop failed: {e:?}"))?;
    rawler_intermediate_to_image_buf(intermediate)
}

fn rawler_intermediate_to_image_buf(
    intermediate: rawler::imgop::develop::Intermediate,
) -> Result<ImageBuf> {
    use rawler::imgop::develop::Intermediate;

    let floor = |v: f32| emulora_math::precision::from_f32(v.max(0.0));
    match intermediate {
        Intermediate::Monochrome(pixels) => {
            let scalars: Vec<emulora_math::precision::Scalar> = pixels
                .data
                .par_iter()
                .flat_map_iter(|&v| {
                    let v = floor(v);
                    [v, v, v]
                })
                .collect();
            Ok(ImageBuf::from_data(
                pixels.width as u32,
                pixels.height as u32,
                scalars,
            ))
        }
        Intermediate::ThreeColor(pixels) => {
            let scalars: Vec<emulora_math::precision::Scalar> = pixels
                .data
                .par_iter()
                .flat_map_iter(|px| [floor(px[0]), floor(px[1]), floor(px[2])])
                .collect();
            Ok(ImageBuf::from_data(
                pixels.width as u32,
                pixels.height as u32,
                scalars,
            ))
        }
        Intermediate::FourColor(pixels) => {
            let scalars: Vec<emulora_math::precision::Scalar> = pixels
                .data
                .par_iter()
                .flat_map_iter(|px| [floor(px[0]), floor(px[1]), floor(px[2])])
                .collect();
            Ok(ImageBuf::from_data(
                pixels.width as u32,
                pixels.height as u32,
                scalars,
            ))
        }
    }
}

#[cfg(test)]
mod input_color_tests {
    use super::*;
    use std::io::Cursor;

    fn cicp_png(transfer_function: u8, icc: Option<Vec<u8>>) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgb;
        info.icc_profile = icc.map(std::borrow::Cow::Owned);
        let encoder = png::Encoder::with_info(&mut bytes, info).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_chunk(png::chunk::cICP, &[12, transfer_function, 0, 1])
            .unwrap();
        writer.write_image_data(&[128, 80, 200]).unwrap();
        writer.finish().unwrap();
        bytes
    }

    #[test]
    fn png_cicp_identifies_display_p3_and_refuses_hdr_transfer() {
        let srgb = PhotoColor::output("sRGB", true)
            .unwrap()
            .icc_profile()
            .unwrap();
        let input = load_png(Cursor::new(cicp_png(13, Some(srgb.clone())))).unwrap();
        assert_eq!(
            input.primaries.color_space(),
            Some(RgbColorSpace::DisplayP3)
        );
        assert_eq!(
            input.pixels.data[0],
            TransferFunction::Srgb.decode(from_f32(128.0 / 255.0))
        );
        assert!(load_png(Cursor::new(cicp_png(16, Some(srgb)))).is_err());
    }

    #[test]
    fn png_decode_preserves_palette_and_sixteen_bit_samples() {
        let mut palette = Vec::new();
        let mut encoder = png::Encoder::new(&mut palette, 2, 1);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_depth(png::BitDepth::One);
        encoder.set_palette(vec![0, 128, 255, 255, 64, 0]);
        encoder.set_trns(vec![0, 255]);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[0b0100_0000]).unwrap();
        writer.finish().unwrap();
        let output = load_png(Cursor::new(palette)).unwrap();
        let expected = [0, 128, 255, 255, 64, 0]
            .map(|v| TransferFunction::Srgb.decode(from_f32(v as f32 / 255.0)));
        assert_eq!(output.pixels.data, expected);

        let mut rgba = Vec::new();
        let mut encoder = png::Encoder::new(&mut rgba, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Sixteen);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[0x12, 0x34, 0x56, 0x78, 0xab, 0xcd, 0, 0])
            .unwrap();
        writer.finish().unwrap();
        let output = load_png(Cursor::new(rgba)).unwrap();
        let expected = [0x1234, 0x5678, 0xabcd]
            .map(|v| TransferFunction::Srgb.decode(from_f32(v as f32 / 65535.0)));
        assert_eq!(output.pixels.data, expected);
    }
}
