use emulora_gpu::{
    ComputeBackend, ExposureLayer, FilmRenderOptions, OutputError, OutputRequestError,
    PreparedExposureLayer, validate_exposure_layers,
};
use emulora_math::{image::ImageBuf, precision::from_f32};
use rayon::prelude::*;

use super::{Pipeline, stage_timings_enabled, working_dimensions};
use crate::{
    color_reference::ColorReference,
    stages::{filming, scanning},
};

impl Pipeline {
    /// Expose multiple scene-linear images onto one frame, then develop and
    /// finish it once. Every image uses the recipe's input primaries and camera
    /// settings. Auto exposure meters each image separately when enabled.
    ///
    /// Weights apply to the individual, optically processed linear exposures,
    /// with no normalization. The working scale matches `try_process`. This
    /// invocation never looks up or publishes a single-frame negative.
    pub fn try_process_multiple_exposures(
        &self,
        layers: &[ExposureLayer<'_>],
        backend: &dyn ComputeBackend,
        options: FilmRenderOptions<'_>,
    ) -> Result<ImageBuf, OutputRequestError> {
        self.process_multiple_exposures_reported(layers, backend, options)
            .map(|(image, _)| image)
    }

    pub(crate) fn process_multiple_exposures_reported(
        &self,
        layers: &[ExposureLayer<'_>],
        backend: &dyn ComputeBackend,
        options: FilmRenderOptions<'_>,
    ) -> Result<(ImageBuf, bool), OutputRequestError> {
        options.check_cancelled()?;
        let space = scanning::output_space(&self.params.io.output_color_space);
        OutputRequestError::check_color_output(space, self.params.io.output_cctf_encoding)?;
        let first = validate_exposure_layers(layers.iter().copied())?;
        let [width, height] = working_dimensions(first, self.params.io.upscale_factor);
        let border = self.prepare_border_135([width, height])?;
        let mut active = layers
            .iter()
            .copied()
            .filter(|layer| layer.weight > 0.0)
            .peekable();
        let color_ref = ColorReference::compute(
            &self.film,
            &self.print,
            &self.params,
            &self.print_illuminant,
            self.print_exposure_factor,
        );

        if backend.is_gpu() && (self.tc_lut.is_some() || self.mallett_core.is_some()) {
            let first = active.peek().copied().unwrap_or(layers[0]);
            let resized_first = self.resized_working(first.image);
            let working_first = resized_first.as_ref().unwrap_or(first.image);
            let usable = active.clone().chain((first.weight == 0.0).then_some(first));
            let resized = usable
                .clone()
                .map(|layer| {
                    options.check_cancelled()?;
                    Ok(if std::ptr::eq(layer.image, first.image) {
                        None
                    } else {
                        self.resized_working(layer.image)
                    })
                })
                .collect::<Result<Vec<_>, OutputError>>()?;
            let options = FilmRenderOptions {
                source: None,
                isolate_photo_caches: true,
                ..options
            };
            let out = self
                .with_gpu_params(working_first, border, &color_ref, |params| {
                    let prepared = usable
                        .zip(&resized)
                        .map(|(layer, image)| {
                            options.check_cancelled()?;
                            let same_image = std::ptr::eq(layer.image, first.image);
                            let image = if same_image {
                                working_first
                            } else {
                                image.as_ref().unwrap_or(layer.image)
                            };
                            let front_matrix = if same_image || !self.params.camera.auto_exposure {
                                *params.front.matrix()
                            } else {
                                *self
                                    .prepare_gpu_front(image, color_ref.filming_exposure_correction)
                                    .expect("the chain has a calibrated front pass")
                                    .matrix()
                            };
                            Ok(PreparedExposureLayer {
                                exposure: ExposureLayer {
                                    image,
                                    weight: layer.weight,
                                },
                                front_matrix,
                            })
                        })
                        .collect::<Result<Vec<_>, OutputError>>()?;
                    backend.try_run_multiple_exposures(params, &prepared, space, options)
                })
                .transpose()?
                .flatten();
            if let Some(out) = out {
                let output = if backend.resident_chain_applies_post_scan() {
                    out
                } else {
                    self.apply_post_scan(out)
                };
                return Ok((output, true));
            }
        }
        if border.is_some() {
            return Err(OutputError::UnsupportedFilmBorder.into());
        }

        let mut combined: Option<ImageBuf> = None;
        let illuminant = filming::select_illuminant(&self.front_illuminant);
        for ExposureLayer { image, weight } in active {
            options.check_cancelled()?;
            let resized = self.resized_working(image);
            let mut raw = filming::expose_linear(
                resized.as_ref().unwrap_or(image),
                &self.params,
                backend,
                self.tc_lut.as_ref(),
                self.mallett_core.as_ref(),
                illuminant,
                color_ref.filming_exposure_correction,
            );
            let scale = from_f32(weight);
            if let Some(sum) = combined.as_mut() {
                sum.data
                    .par_iter_mut()
                    .zip(&raw.data)
                    .for_each(|(dst, &src)| *dst += scale * src);
            } else {
                if weight != 1.0 {
                    raw.data.par_iter_mut().for_each(|value| *value *= scale);
                }
                combined = Some(raw);
            }
        }
        options.check_cancelled()?;
        let raw = combined.unwrap_or_else(|| ImageBuf::new(width, height));
        let log_raw = filming::linear_to_log_exposure(raw);
        let result =
            self.finish_log_exposure(&log_raw, backend, &color_ref, stage_timings_enabled(), None);
        options.check_cancelled()?;
        Ok((result, false))
    }
}
