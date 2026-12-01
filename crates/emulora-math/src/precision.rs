/// Precision type alias for the pixel pipeline.
///
/// Default: f32 for GPU speed and memory efficiency.
/// With `--features precision-f64`: f64 for 1:1 parity with Python.
///
/// The calibration chain (Hanatos2025 tc/b, CAT02 adaptation, exposure factor)
/// always uses f64 regardless of this flag.

#[cfg(feature = "precision-f64")]
pub type Scalar = f64;
#[cfg(not(feature = "precision-f64"))]
pub type Scalar = f32;

/// Convert f64 to Scalar (no-op in f64 mode, truncation in f32 mode).
#[inline(always)]
pub fn from_f64(v: f64) -> Scalar {
    v as Scalar
}

/// Convert Scalar to f64 (no-op in f64 mode, promotion in f32 mode).
#[inline(always)]
#[allow(
    clippy::unnecessary_cast,
    reason = "Scalar resolves to f32 or f64 depending on the feature."
)]
pub fn to_f64(v: Scalar) -> f64 {
    v as f64
}

/// Convert f32 to Scalar.
#[inline(always)]
pub fn from_f32(v: f32) -> Scalar {
    v as Scalar
}

/// Move f32 samples into the working precision without copying in f32 builds.
pub fn from_f32_vec(samples: Vec<f32>) -> Vec<Scalar> {
    #[cfg(not(feature = "precision-f64"))]
    {
        samples
    }
    #[cfg(feature = "precision-f64")]
    {
        samples.into_iter().map(f64::from).collect()
    }
}

/// Convert Scalar to f32.
#[inline(always)]
#[allow(
    clippy::unnecessary_cast,
    reason = "Scalar resolves to f32 or f64 depending on the feature."
)]
pub fn to_f32(v: Scalar) -> f32 {
    v as f32
}

/// Zero constant.
pub const ZERO: Scalar = 0.0;
/// One constant.
pub const ONE: Scalar = 1.0;

/// Scalar-aware pow(10, x).
#[inline(always)]
pub fn pow10(x: Scalar) -> Scalar {
    from_f64(10.0).powf(x)
}

/// Scalar-aware log10.
#[inline(always)]
pub fn log10(x: Scalar) -> Scalar {
    x.log10()
}

/// Scalar-aware powf.
#[inline(always)]
pub fn powf(base: Scalar, exp: Scalar) -> Scalar {
    base.powf(exp)
}

/// sRGB OETF (linear → gamma) for Scalar.
#[inline(always)]
pub fn srgb_encode(x: Scalar) -> Scalar {
    let threshold = from_f64(0.0031308);
    if x <= threshold {
        from_f64(12.92) * x
    } else {
        from_f64(1.055) * powf(x, from_f64(1.0 / 2.4)) - from_f64(0.055)
    }
}

/// sRGB EOTF (gamma → linear) for Scalar.
#[inline(always)]
pub fn srgb_decode(x: Scalar) -> Scalar {
    let threshold = from_f64(0.04045);
    if x <= threshold {
        x / from_f64(12.92)
    } else {
        powf((x + from_f64(0.055)) / from_f64(1.055), from_f64(2.4))
    }
}

/// Transfer from linear light to the stored RGB code and back.
/// Discriminants are shared with the resident post-scan shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TransferFunction {
    Linear = 0,
    Srgb = 1,
    AdobeRgb = 2,
    ProPhotoRgb = 3,
    Rec2020 = 4,
}

// ITU-R BT.2020, with the continuous constants from ITU-T F.780.6 Table 2.
pub const REC2020_ALPHA: f64 = 1.09929682680944;
pub const REC2020_BETA: f64 = 0.018053968510807;

impl TransferFunction {
    pub fn encode(self, x: Scalar) -> Scalar {
        match self {
            Self::Linear => x,
            Self::Srgb => srgb_encode(x),
            Self::AdobeRgb => x.powf(from_f64(256.0 / 563.0)),
            // ISO 22028-2 ROMM RGB.
            Self::ProPhotoRgb if x <= from_f64(1.0 / 512.0) => 16.0 * x,
            Self::ProPhotoRgb => x.powf(from_f64(1.0 / 1.8)),
            Self::Rec2020 if x < from_f64(REC2020_BETA) => 4.5 * x,
            Self::Rec2020 => {
                from_f64(REC2020_ALPHA) * x.powf(from_f64(0.45)) - from_f64(REC2020_ALPHA - 1.0)
            }
        }
    }

    pub fn decode(self, x: Scalar) -> Scalar {
        match self {
            Self::Linear => x,
            Self::Srgb => srgb_decode(x),
            Self::AdobeRgb => x.powf(from_f64(563.0 / 256.0)),
            Self::ProPhotoRgb if x <= from_f64(1.0 / 32.0) => x / 16.0,
            Self::ProPhotoRgb => x.powf(from_f64(1.8)),
            Self::Rec2020 if x < from_f64(4.5 * REC2020_BETA) => x / 4.5,
            Self::Rec2020 => ((x + from_f64(REC2020_ALPHA - 1.0)) / from_f64(REC2020_ALPHA))
                .powf(from_f64(1.0 / 0.45)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colorspace::RgbColorSpace;

    #[test]
    fn standard_transfers_round_trip_and_match_reference_codes() {
        for space in RgbColorSpace::ALL {
            let trc = space.transfer();
            for value in (0..=4096).map(|code| code as f64 / 4096.0).chain([
                0.0031308,
                1.0 / 512.0,
                REC2020_BETA,
                REC2020_BETA + 1e-7,
            ]) {
                let linear = from_f64(value);
                let code = trc.encode(linear);
                assert!(
                    (trc.decode(code) - linear).abs() < from_f64(1e-6),
                    "{space:?} at {value}"
                );
            }
        }
        assert_eq!(
            TransferFunction::ProPhotoRgb.encode(from_f64(1.0 / 512.0)),
            from_f64(1.0 / 32.0)
        );
        assert_eq!(
            TransferFunction::AdobeRgb.decode(from_f64(0.5)),
            from_f64(0.5).powf(from_f64(563.0 / 256.0))
        );
        assert!(
            (TransferFunction::Rec2020.encode(from_f64(0.01)) - from_f64(0.045)).abs()
                < from_f64(1e-7)
        );
    }
}
