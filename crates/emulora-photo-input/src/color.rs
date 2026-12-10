use anyhow::{Context, Result, bail};
use emulora_math::{
    colorspace::{RgbColorSpace, chromatic_adaptation_matrix_bradford_f64, mat3_product_f64},
    precision::{REC2020_ALPHA, REC2020_BETA, TransferFunction, from_f32, to_f32},
    spectral::colorspace_white_xyz_f64,
};
use moxcms::{ColorProfile, DataColorSpace, LocalizableString, ProfileText, ToneReprCurve, Xyzd};

/// Primaries and transfer of decoded raster samples or an export buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoColor {
    pub space: RgbColorSpace,
    pub transfer: TransferFunction,
}

impl PhotoColor {
    pub fn output(space: &str, encode: bool) -> Result<Self> {
        let space = RgbColorSpace::from_name(space)
            .ok_or_else(|| anyhow::anyhow!("unsupported output RGB color space: {space}"))?;
        if encode && space.is_linear_working_space() {
            bail!(
                "{} output is linear and cannot enable CCTF encoding",
                space.name()
            );
        }
        let transfer = if encode {
            space.transfer()
        } else {
            TransferFunction::Linear
        };
        Ok(Self { space, transfer })
    }

    pub fn icc_profile(self) -> Result<Vec<u8>> {
        let mut profile = reference_profile(self.space);
        // ICC v4 colorants and mediaWhitePoint are relative to PCS D50.
        // The chad tag records the actual white adaptation, not its cone basis.
        let d50 = profile.white_point;
        profile.media_white_point = Some(d50);
        profile.chromatic_adaptation =
            (self.space != RgbColorSpace::ProPhotoRgb).then(|| moxcms::Matrix3d {
                v: chromatic_adaptation_matrix_bradford_f64(
                    colorspace_white_xyz_f64(self.space.name()),
                    [d50.x, d50.y, d50.z],
                ),
            });
        // Matrix colorants and RGB tone curves are the single signal in the
        // profile; avoid contradictory CICP tags in a linear RGB file.
        profile.cicp = None;
        let curve = match self.transfer {
            TransferFunction::Linear => ToneReprCurve::Lut(Vec::new()),
            TransferFunction::Srgb => ToneReprCurve::Parametric(vec![
                2.4,
                1.0 / 1.055,
                0.055 / 1.055,
                1.0 / 12.92,
                0.04045,
            ]),
            TransferFunction::AdobeRgb => moxcms::curve_from_gamma(563.0 / 256.0),
            TransferFunction::ProPhotoRgb => {
                ToneReprCurve::Parametric(vec![1.8, 1.0, 0.0, 1.0 / 16.0, 1.0 / 32.0])
            }
            TransferFunction::Rec2020 => ToneReprCurve::Parametric(vec![
                1.0 / 0.45,
                (1.0 / REC2020_ALPHA) as f32,
                ((REC2020_ALPHA - 1.0) / REC2020_ALPHA) as f32,
                1.0 / 4.5,
                (4.5 * REC2020_BETA) as f32,
            ]),
        };
        profile.red_trc = Some(curve.clone());
        profile.green_trc = Some(curve.clone());
        profile.blue_trc = Some(curve);
        let name = if self.transfer == TransferFunction::Linear {
            format!("{} (linear)", self.space.name())
        } else {
            self.space.name().to_owned()
        };
        profile.description = Some(ProfileText::Localizable(vec![LocalizableString::new(
            "en".to_owned(),
            "US".to_owned(),
            name,
        )]));
        profile.copyright = Some(ProfileText::Localizable(vec![LocalizableString::new(
            "en".to_owned(),
            "US".to_owned(),
            "Copyright (c) Emulora contributors".to_owned(),
        )]));
        profile.encode().context("encoding RGB ICC profile")
    }
}

fn reference_profile(space: RgbColorSpace) -> ColorProfile {
    match space {
        RgbColorSpace::Srgb => ColorProfile::new_srgb(),
        RgbColorSpace::DisplayP3 => ColorProfile::new_display_p3(),
        RgbColorSpace::AdobeRgb => ColorProfile::new_adobe_rgb(),
        RgbColorSpace::ProPhotoRgb => ColorProfile::new_pro_photo_rgb(),
        RgbColorSpace::Rec2020 => ColorProfile::new_bt2020(),
        RgbColorSpace::Aces2065 => ColorProfile::new_aces_aces_2065_1_linear(),
        RgbColorSpace::AcesCg => {
            let mut profile = ColorProfile::new_aces_cg_linear();
            // The template uses a 6000 K illuminant. Use the ACES white
            // chromaticity for the PCS colorants as well as the chad tag.
            let d50 = profile.white_point;
            let adapt = chromatic_adaptation_matrix_bradford_f64(
                colorspace_white_xyz_f64(space.name()),
                [d50.x, d50.y, d50.z],
            );
            let colorants = mat3_product_f64(adapt, space.rgb_to_xyz());
            [
                profile.red_colorant,
                profile.green_colorant,
                profile.blue_colorant,
            ] = std::array::from_fn(|col| Xyzd {
                x: colorants[0][col],
                y: colorants[1][col],
                z: colorants[2][col],
            });
            profile
        }
    }
}

/// Identify matrix-shaper RGB profiles by their PCS colorants and TRCs.
/// Descriptions are labels and cannot establish how the samples are encoded.
pub(crate) fn identify_icc(bytes: &[u8]) -> Result<PhotoColor> {
    let profile = ColorProfile::new_from_slice(bytes).context("invalid embedded ICC profile")?;
    if profile.color_space != DataColorSpace::Rgb
        || profile.pcs != DataColorSpace::Xyz
        || [
            &profile.lut_a_to_b_perceptual,
            &profile.lut_a_to_b_colorimetric,
            &profile.lut_a_to_b_saturation,
            &profile.lut_b_to_a_perceptual,
            &profile.lut_b_to_a_colorimetric,
            &profile.lut_b_to_a_saturation,
        ]
        .into_iter()
        .any(Option::is_some)
    {
        bail!("unsupported embedded ICC profile (requires a standard RGB matrix profile)");
    }
    let colorants = |profile: &ColorProfile| {
        [
            profile.red_colorant,
            profile.green_colorant,
            profile.blue_colorant,
        ]
    };
    let coords = |p: Xyzd| [p.x, p.y, p.z];
    let space = RgbColorSpace::ALL
        .into_iter()
        .find(|&space| {
            colorants(&profile)
                .into_iter()
                .flat_map(coords)
                .zip(
                    colorants(&reference_profile(space))
                        .into_iter()
                        .flat_map(coords),
                )
                .all(|(actual, expected)| (actual - expected).abs() < 0.003)
        })
        .ok_or_else(|| anyhow::anyhow!("unsupported embedded ICC RGB primaries"))?;
    let mut curves = Vec::new();
    for curve in [&profile.red_trc, &profile.green_trc, &profile.blue_trc] {
        let curve = curve
            .as_ref()
            .context("embedded RGB ICC profile has a missing tone curve")?;
        curves.push(
            curve
                .make_linear_evaluator()
                .context("invalid embedded ICC tone curve")?,
        );
    }
    for transfer in [space.transfer(), TransferFunction::Linear] {
        // Include toe samples to distinguish sRGB from pure gamma profiles.
        let samples = [0.001, 0.004, 0.01, 0.02, 0.03, 0.04]
            .into_iter()
            .chain((0..=64).map(|i| i as f32 / 64.0));
        if samples.into_iter().all(|x| {
            let expected = to_f32(transfer.decode(from_f32(x)));
            curves
                .iter()
                .all(|curve| (curve.evaluate_value(x) - expected).abs() < 0.001)
        }) {
            return Ok(PhotoColor { space, transfer });
        }
    }
    bail!("unsupported embedded ICC tone curves for {}", space.name());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icc_profile_colorants_and_tone_curves_match_the_encoding() {
        for space in RgbColorSpace::ALL {
            for transfer in [TransferFunction::Linear, space.transfer()] {
                let color = PhotoColor { space, transfer };
                let bytes = color.icc_profile().unwrap();
                let profile = ColorProfile::new_from_slice(&bytes).unwrap();
                let evaluator = profile.red_trc.unwrap().make_linear_evaluator().unwrap();
                for x in [0.0, 0.01, 0.03125, 0.04, 0.081, 0.5, 1.0] {
                    let expected = to_f32(transfer.decode(from_f32(x)));
                    assert!(
                        (evaluator.evaluate_value(x) - expected).abs() < 1e-4,
                        "{color:?} at {x}"
                    );
                }
                assert_eq!(identify_icc(&bytes).unwrap(), color);
            }
        }
    }

    #[test]
    fn description_cannot_pass_off_unknown_colorimetry_as_srgb() {
        let mut profile = ColorProfile::new_dci_p3();
        profile.description = ColorProfile::new_srgb().description;
        assert!(identify_icc(&profile.encode().unwrap()).is_err());
        assert!(identify_icc(b"not an ICC profile").is_err());
    }
}
