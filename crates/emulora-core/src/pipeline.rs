/// 3-stage simulation pipeline: Filming → Printing → Scanning.
///
/// Full calibration chain:
///   1. Load spectra LUT → compute TC LUT for film sensitivity
///   2. Process virtual gray card through filming to get midgray spectral density
///   3. Compute print exposure normalization factor from midgray spectral density
///   4. Pass all calibration data to the pipeline stages
use std::path::Path;
use std::time::Instant;

use emulora_gpu::ComputeBackend;
use emulora_math::image::ImageBuf;
use emulora_math::spectral::TcLut;

#[path = "grain_layers.rs"]
mod grain_layers;
#[path = "multiple_exposure.rs"]
mod multiple_exposure;

pub use emulora_gpu::ExposureLayer;

/// Diagnostic helper: when env var `$var` is set, dump the image's f64
/// pixel data to that path as a raw little-endian f64 blob. Used to
/// bisect the Python ↔ Rust drift one stage at a time without
/// modifying call sites. Silent no-op when the env var is unset.
fn dump_if_env(var: &str, image: &ImageBuf) {
    let Ok(path) = std::env::var(var) else {
        return;
    };
    let bytes: Vec<u8> = image
        .data
        .iter()
        .flat_map(|&v| (v as f64).to_le_bytes())
        .collect();
    match std::fs::write(&path, &bytes) {
        Ok(()) => tracing::info!(
            path = %path,
            count = image.data.len(),
            "dumped f64 buffer for {}",
            var
        ),
        Err(e) => tracing::error!("dump {var} → {path}: {e}"),
    }
}

fn stage_timings_enabled() -> bool {
    std::env::var_os("EMULORA_STAGE_TIMINGS").is_some()
}

fn print_stage_timing(enabled: bool, stage: &str, start: Instant) {
    if enabled {
        eprintln!("stage {stage}: {} ms", start.elapsed().as_millis());
    }
}

use crate::enlarger;
use crate::params::CameraFilter;
use crate::params::RuntimeParams;
use crate::profile::Profile;
use crate::spectral_service;
use crate::stages;
use crate::stages::filming::select_illuminant;
use crate::stock_setup::{ResolvedStockSetup, StockDefaults};

fn validate_spectral_recipe(params: &RuntimeParams) -> Result<(), String> {
    if !(0.0..=2.0).contains(&params.film_render.leuco_cyan_coupling) {
        return Err("film_render.leuco_cyan_coupling must be in [0, 2]".into());
    }
    if !(0.0..=1.0).contains(&params.film_render.bleach_bypass) {
        return Err("film_render.bleach_bypass must be in [0, 1]".into());
    }
    if !(0.0..=1.0).contains(&params.print_render.bleach_bypass) {
        return Err("print_render.bleach_bypass must be in [0, 1]".into());
    }
    let parse_space = |direction, space: &str| {
        emulora_math::colorspace::RgbColorSpace::from_name(space)
            .ok_or_else(|| format!("unsupported spectral {direction} primaries: {space}"))
    };
    parse_space("input", &params.io.input_color_space)?;
    let output = parse_space("output", &params.io.output_color_space)?;
    emulora_gpu::OutputRequestError::check_color_output(output, params.io.output_cctf_encoding)
        .map_err(|err| err.to_string())?;
    if params.io.input_cctf_decoding {
        return Err(
            "spectral input must be linear (decode the input transfer function before rendering)"
                .into(),
        );
    }
    for (name, [strength, center, width]) in [
        ("filter_uv", params.camera.filter_uv),
        ("filter_ir", params.camera.filter_ir),
    ] {
        if !(0.0..=1.0).contains(&strength)
            || (strength > 0.0 && (!center.is_finite() || !width.is_finite() || width <= 0.0))
        {
            return Err(format!(
                "{name} requires strength 0..1, a finite centre and positive width in nm"
            ));
        }
    }
    if params.settings.apply_hanatos2025_adaptation_surface
        && params.settings.rgb_to_raw_method != "hanatos2025"
    {
        return Err("Hanatos adaptation surface requires hanatos2025".into());
    }
    // Preserve the unsupported-setting error for existing recipe callers.
    if params.settings.spectral_gaussian_blur != 0.0 {
        return Err("spectral_gaussian_blur is not implemented".into());
    }
    Ok(())
}

fn apply_film_specific_params(film: &Profile, params: &mut RuntimeParams) {
    if film.is_positive() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.12, 0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.12, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.06, 0.06];
    } else if film.is_negative() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.336, 0.319, 0.273];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.353, 0.302];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.154, 0.353];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.168, 0.226];
    }

    // Monochrome grain is derived from the film, never user-set — clear it
    // for colour so a stray params file can't correlate the colour channels'
    // noise.
    params.film_render.grain.monochrome = film.is_bw();
    if film.is_bw() {
        // Upstream n_channels==1 semantics (`match_channels` keeps channel 0
        // of every per-channel tuple; the DIR matrix is 1×1 self-inhibition
        // with no interlayer terms). Forcing the arrays to channel-0 keeps the
        // broadcast 3-channel engine numerically identical to the upstream
        // single-channel run.
        let dir = &mut params.film_render.dir_couplers;
        dir.gamma_samelayer_rgb = [dir.gamma_samelayer_rgb[0]; 3];
        dir.gamma_interlayer_r_to_gb = [0.0, 0.0];
        dir.gamma_interlayer_g_to_rb = [0.0, 0.0];
        dir.gamma_interlayer_b_to_rg = [0.0, 0.0];
        let g = &mut params.film_render.grain;
        g.agx_particle_scale = [g.agx_particle_scale[0]; 3];
        g.density_min = [g.density_min[0]; 3];
        g.uniformity = [g.uniformity[0]; 3];
        let h = &mut params.film_render.halation;
        h.halation_strength = [h.halation_strength[0]; 3];
        h.scatter_core_um = [h.scatter_core_um[0]; 3];
        h.scatter_tail_um = [h.scatter_tail_um[0]; 3];
        h.scatter_tail_weight = [h.scatter_tail_weight[0]; 3];
        h.halation_first_sigma_um = [h.halation_first_sigma_um[0]; 3];
    }
}

/// Inputs consumed before dispatch. Profiles and resource generations belong
/// to the caller's cache identity. Grade packs and database neutrals override manual values.
#[derive(Clone, PartialEq)]
struct CalibrationInputs {
    method: String,
    window: bool,
    surface: bool,
    cat16: bool,
    input_gamut: crate::params::InputGamutCompressParams,
    development: [Option<f64>; 2],
    paper_grade: Option<crate::params::PaperGrade>,
    negative_bleach: Option<[f32; 2]>,
    film_gamma: f32,
    filter: CameraFilter,
    spectral_cuts: [Option<([f32; 3], bool)>; 2],
    filter_input_space: Option<String>,
    compensate_filter: bool,
    illuminant: String,
    database: bool,
    manual_neutrals: Option<[f32; 3]>,
    shifts: [f32; 2],
    preflash: [f32; 3],
    normalize: bool,
    compensated_ev: Option<f32>,
}

impl CalibrationInputs {
    fn from_params(p: &RuntimeParams, calibrated_neutrals: bool, graded_paper: bool) -> Self {
        let e = &p.enlarger;
        Self {
            method: p.settings.rgb_to_raw_method.clone(),
            window: p.settings.apply_hanatos2025_adaptation_window,
            surface: p.settings.apply_hanatos2025_adaptation_surface,
            spectral_cuts: [p.camera.filter_uv, p.camera.filter_ir]
                .map(|cut| (cut[0] != 0.).then_some((cut, p.camera.normalize_camera_cuts))),
            cat16: p.settings.use_cat16,
            input_gamut: p.io.input_gamut_compress.clone(),
            development: [
                p.film_render.development_time,
                p.print_render.development_time,
            ],
            paper_grade: if p.io.scan_film {
                None
            } else if graded_paper {
                Some(p.print_render.paper_grade.unwrap_or_default())
            } else {
                p.print_render.paper_grade
            },
            negative_bleach: p.film_render.negative_silver(),
            film_gamma: p.film_render.density_curve_gamma,
            filter: p.camera.photographic_filter,
            filter_input_space: p
                .camera
                .photographic_filter
                .has_glass()
                .then(|| p.io.input_color_space.clone()),
            compensate_filter: p.camera.photographic_filter.has_glass()
                && p.camera.compensate_filter,
            illuminant: e.illuminant.clone(),
            database: p.settings.neutral_print_filters_from_database,
            manual_neutrals: (!calibrated_neutrals).then_some([
                e.c_filter_neutral,
                e.m_filter_neutral,
                e.y_filter_neutral,
            ]),
            shifts: [e.m_filter_shift, e.y_filter_shift],
            preflash: [
                e.preflash_exposure,
                e.preflash_m_filter_shift,
                e.preflash_y_filter_shift,
            ],
            normalize: e.normalize_print_exposure,
            compensated_ev: e
                .print_exposure_compensation
                .then_some(p.camera.exposure_compensation_ev),
        }
    }
}

// Film profiles and the spectral front are immutable for a checked refresh.
// Uniform calibration patches use local DIR only; spatial radii and grain are
// deliberately absent from this print-side preparation key.
#[derive(Clone, PartialEq)]
struct HueCalibration {
    film_gamma: f32,
    local_dir: Option<[f64; 12]>,
    morph: crate::params::PrintCurvesMorphParams,
}

impl HueCalibration {
    fn new(p: &RuntimeParams) -> Self {
        let d = &p.film_render.dir_couplers;
        let [r, g, b] = d.gamma_samelayer_rgb;
        let [rg, rb] = d.gamma_interlayer_r_to_gb;
        let [gr, gb] = d.gamma_interlayer_g_to_rb;
        let [br, bg] = d.gamma_interlayer_b_to_rg;
        Self {
            film_gamma: p.film_render.density_curve_gamma,
            local_dir: d.active.then_some([
                d.amount,
                d.inhibition_samelayer,
                d.inhibition_interlayer,
                r,
                g,
                b,
                rg,
                rb,
                gr,
                gb,
                br,
                bg,
            ]),
            morph: p.print_render.density_curves_morph.clone(),
        }
    }
}

#[derive(Clone)]
pub struct Pipeline {
    negative_hue: Option<(HueCalibration, std::sync::Arc<emulora_gpu::NegativeHue>)>,
    pub film: Profile,
    pub print: Profile,
    pub params: RuntimeParams,
    tc_lut: Option<TcLut>,
    /// Mallett2019 reflectance-basis core matrix (linear-sRGB → raw), when that
    /// upsampler is selected instead of the hanatos2025 tc LUT. Mutually
    /// exclusive with `tc_lut`.
    mallett_core: Option<[[f64; 3]; 3]>,
    /// Illuminant used by the RGB→tc projection before TC LUT lookup.
    /// Most methods use the film reference illuminant; arctic2026beta04
    /// recovers reflectance in D65 coordinates and relights separately.
    front_illuminant: String,
    filter_factor_ev: f64,
    /// Print exposure normalization factor (1/geomean of midgray raw through enlarger).
    print_exposure_factor: f64,
    /// Filtered enlarger illuminant for printing stage (f64 for Python parity).
    print_illuminant: Vec<f64>,
    /// Constant preflash raw 3-vector added to the print exposure before the
    /// inner log10. `[0; 3]` unless the enlarger preflash is active.
    preflash_raw: [f64; 3],
    /// Output gamut compressor (built once; identity unless oklch is enabled).
    output_gamut: crate::gamut_compression::OutputGamutCompress,
    /// Opt-in physical stock defaults.
    stock_defaults: Option<ResolvedStockSetup>,
    calibration: Option<CalibrationInputs>,
    calibrated_neutrals: Option<[f32; 3]>,
}

impl Pipeline {
    /// Measure the neutral paper-print or slide response using this prepared calibration.
    /// No scene metering or render-state changes are applied to the caller.
    pub fn measure_latitude(
        &self,
        backend: &dyn ComputeBackend,
    ) -> Result<crate::latitude::MediumLatitude, String> {
        if self.calibration.is_none() {
            return Err("latitude requires a calibrated spectral pipeline".into());
        }
        crate::latitude::measure(self, backend)
    }

    /// Accessor for the pre-computed TC LUT (used by parity tests).
    pub fn tc_lut(&self) -> Option<&TcLut> {
        self.tc_lut.as_ref()
    }
    /// Extra camera EV needed to restore the unfiltered neutral reference.
    pub fn filter_factor_ev(&self) -> f64 {
        self.filter_factor_ev
    }

    /// Accessor for the print exposure factor (parity tests).
    pub fn print_exposure_factor(&self) -> f64 {
        self.print_exposure_factor
    }
    /// Accessor for the filtered print illuminant (parity tests).
    pub fn print_illuminant_slice(&self) -> &[f64] {
        &self.print_illuminant
    }
    /// Accessor for the constant preflash raw vector (parity tests / debug).
    pub fn preflash_raw(&self) -> [f64; 3] {
        self.preflash_raw
    }

    /// Physical stock defaults selected when constructing this pipeline.
    pub fn stock_defaults(&self) -> Option<StockDefaults> {
        self.stock_defaults.map(ResolvedStockSetup::selection)
    }

    /// Refresh a spectral pipeline for the same profiles, resources and stock setup.
    /// On `None`, rebuild from the original profiles and propagate constructor errors.
    /// Resource changes always require a new pipeline.
    pub fn refreshed(&self, params: RuntimeParams) -> Option<Self> {
        let params = self.normalized_refresh_params(params)?;
        let mut next = self.clone();
        next.apply_refreshed_params(params)?;
        Some(next)
    }

    /// Reuse the existing spectral tables on an exclusively owned pipeline.
    /// A miss leaves the last successful recipe intact. Rebuild from the original
    /// profiles to recalibrate or report the reason for an unsupported recipe.
    pub fn refresh_in_place(&mut self, params: RuntimeParams) -> bool {
        self.normalized_refresh_params(params)
            .and_then(|p| self.apply_refreshed_params(p))
            .is_some()
    }

    fn normalized_refresh_params(&self, mut params: RuntimeParams) -> Option<RuntimeParams> {
        validate_spectral_recipe(&params).ok()?;
        let key = CalibrationInputs::from_params(
            &params,
            self.calibrated_neutrals.is_some(),
            self.print.data.paper_grades.is_some(),
        );
        if self.calibration.as_ref() != Some(&key) {
            return None;
        }
        if let Some([c, m, y]) = self.calibrated_neutrals {
            params.enlarger.c_filter_neutral = c;
            params.enlarger.m_filter_neutral = m;
            params.enlarger.y_filter_neutral = y;
        }
        if let Some(setup) = self.stock_defaults {
            setup.before_calibration(&mut params);
        }
        apply_film_specific_params(&self.film, &mut params);
        if let Some(setup) = self.stock_defaults {
            setup.after_calibration(&mut params);
        }
        Some(params)
    }

    fn apply_refreshed_params(&mut self, params: RuntimeParams) -> Option<()> {
        let gamut = crate::gamut_compression::OutputGamutCompress::build_checked(
            &params.io.output_gamut_compress,
            &params.io.output_color_space,
        )
        .ok()?;
        let previous = std::mem::replace(&mut self.params, params);
        // Hue preparation reads the effective recipe and publishes its tables only on success.
        if self.refresh_negative_hue().is_err() {
            self.params = previous;
            return None;
        }
        self.output_gamut = gamut;
        Some(())
    }
}

impl Pipeline {
    /// Create pipeline without spectral LUT (simplified path).
    pub fn new(film: Profile, print: Profile, params: RuntimeParams) -> Self {
        // B&W profiles must be resolved on every construction path —
        // an unresolved family would read development-time columns as
        // R/G/B channels.
        let film = crate::profile::resolve_for_render(film, params.film_render.development_time);
        let print = crate::profile::resolve_for_render(print, params.print_render.development_time);
        let print_illuminant = enlarger::enlarger_filtered_illuminant_f64(
            &params.enlarger.illuminant,
            params.enlarger.c_filter_neutral as f64,
            (params.enlarger.m_filter_neutral + params.enlarger.m_filter_shift) as f64,
            (params.enlarger.y_filter_neutral + params.enlarger.y_filter_shift) as f64,
        );
        let output_gamut = crate::gamut_compression::OutputGamutCompress::build(
            &params.io.output_gamut_compress,
            &params.io.output_color_space,
        );
        let front_illuminant = film.info.reference_illuminant.clone();
        Self {
            film,
            print,
            params,
            negative_hue: None,
            tc_lut: None,
            mallett_core: None,
            front_illuminant,
            filter_factor_ev: 0.0,
            print_exposure_factor: 1.0,
            print_illuminant,
            preflash_raw: [0.0; 3],
            output_gamut,
            stock_defaults: None,
            calibration: None,
            calibrated_neutrals: None,
        }
    }

    /// Build the normal spectral pipeline with a versioned, opt-in set of
    /// physical stock defaults. Halation is set before calibration and slide DIR
    /// overrides are applied after it. The caller supplies the runtime recipe.
    pub fn new_with_spectral_and_stock_defaults(
        mut film: Profile,
        mut print: Profile,
        mut params: RuntimeParams,
        data_dir: &Path,
        setup: StockDefaults,
    ) -> Result<Self, String> {
        let resolved = setup.resolve(&film).map_err(|error| error.to_string())?;
        // Use the v1 daylight fallbacks consistently throughout the pipeline.
        if !matches!(
            film.info.reference_illuminant.as_str(),
            "D50" | "D55" | "D65"
        ) {
            film.info.reference_illuminant = "D55".into();
        }
        for material in [&mut film, &mut print] {
            if !matches!(
                material.info.viewing_illuminant.as_str(),
                "D50" | "D55" | "D65"
            ) {
                material.info.viewing_illuminant = "D50".into();
            }
        }
        resolved.before_calibration(&mut params);
        let mut pipeline = Self::new_with_spectral(film, print, params, data_dir)?;
        resolved.after_calibration(&mut pipeline.params);
        pipeline.stock_defaults = Some(resolved);
        Ok(pipeline)
    }

    /// Calibrate the selected spectral upsampler and the stock/print pair for linear input.
    pub fn new_with_spectral(
        film: Profile,
        print: Profile,
        mut params: RuntimeParams,
        data_dir: &Path,
    ) -> Result<Self, String> {
        validate_spectral_recipe(&params)?;
        if params.film_render.bleach_bypass > 0.0 && !film.supports_negative_bleach() {
            return Err("negative bleach bypass requires a colour negative".into());
        }
        // B&W profiles: collapse the development-time family to the selected
        // time and broadcast the single channel onto the 3-channel engine
        // layout. Must happen before anything reads the profile data.
        let film = crate::profile::resolve_for_render(film, params.film_render.development_time);
        let print = crate::profile::resolve_for_render(print, params.print_render.development_time);

        // Python parity: mirror `_apply_film_specifics` in
        // `spektrafilm/runtime/params_builder.py`. Python applies these
        // overrides inside `digest_params()` before the pipeline runs,
        // so a fresh `RuntimeParams::default()` does NOT match what
        // Python uses. The DIR-coupler gammas in particular differ
        // between positive and negative films.
        apply_film_specific_params(&film, &mut params);

        // Python parity: look up per-(print, illuminant, film) neutral filter values from
        // the JSON database — matches `apply_database_neutral_print_filters`. Defaults to
        // params.enlarger.{c,m,y}_filter_neutral when the combo isn't in the database.
        // Keep the f64 lookup values around (params is f32) — narrowing to
        // f32 here costs ~4e-8 precision through the `10^(-cc/100)` step.
        let grade_pack = if params.io.scan_film {
            None
        } else if let Some(grades) = &print.data.paper_grades {
            if params.enlarger.illuminant != "TH-KG3" {
                return Err("multigrade paper grades are calibrated for TH-KG3".into());
            }
            Some(grades[params.print_render.paper_grade.unwrap_or_default() as usize])
        } else if params.print_render.paper_grade.is_some() {
            return Err("selected print paper has no grade calibration".into());
        } else {
            None
        };
        let neutral_cmy_f64 = if let Some(pack) = grade_pack {
            Some([0.0, pack.magenta, pack.yellow])
        } else if params.settings.neutral_print_filters_from_database {
            let db = crate::neutral_filters::NeutralFilters::load(data_dir)?;
            let print_stock = print.info.stock.as_deref().unwrap_or("");
            let film_stock = film.info.stock.as_deref().unwrap_or("");
            db.lookup(print_stock, &params.enlarger.illuminant, film_stock)
        } else {
            None
        };
        if let Some([c, m, y]) = neutral_cmy_f64 {
            params.enlarger.c_filter_neutral = c as f32;
            params.enlarger.m_filter_neutral = m as f32;
            params.enlarger.y_filter_neutral = y as f32;
        }
        let cmy_f64 = neutral_cmy_f64.unwrap_or([
            params.enlarger.c_filter_neutral as f64,
            params.enlarger.m_filter_neutral as f64,
            params.enlarger.y_filter_neutral as f64,
        ]);
        let (c_neutral_f64, m_neutral_f64, y_neutral_f64) = (cmy_f64[0], cmy_f64[1], cmy_f64[2]);

        // Film sensitivity: Python `sensitivity = np.nan_to_num(10 ** log_sensitivity)` — f64.
        let filter = params.camera.photographic_filter;
        let mut sensitivity: Vec<[f64; 3]> = if filter == CameraFilter::Off {
            film.log_sensitivity_f64()
                .into_iter()
                .map(|row| row.map(|v| 10.0_f64.powf(v)))
                .collect()
        } else {
            if !film.is_bw() {
                return Err("photographic filters require a monochrome film profile".into());
            }
            let wl = &film.data.wavelengths;
            if wl.len() != 81
                || wl.len() != film.data.log_sensitivity.len()
                || wl
                    .iter()
                    .enumerate()
                    .any(|(i, &nm)| nm != 380.0 + 5.0 * i as f64)
            {
                return Err(
                    "measured monochrome response requires the 380-780 nm, 5 nm film grid".into(),
                );
            }
            // Resolved monochrome profiles broadcast their measured emulsion to RGB.
            film.data
                .log_sensitivity
                .iter()
                .map(|row| {
                    let log_s = row[0];
                    [if log_s.is_nan() {
                        0.0
                    } else {
                        10.0_f64.powf(log_s)
                    }; 3]
                })
                .collect()
        };

        let (_, ref_illuminant_f64) = crate::profile_illuminant::spectrum(
            &film.info.reference_illuminant,
        )
        .ok_or_else(|| {
            format!(
                "unknown film reference illuminant {:?}",
                film.info.reference_illuminant
            )
        })?;
        if params.camera.filter_uv[0] != 0. || params.camera.filter_ir[0] != 0. {
            spectral_service::apply_camera_cuts(
                &mut sensitivity,
                &film.data.wavelengths,
                ref_illuminant_f64,
                params.camera.filter_uv,
                params.camera.filter_ir,
                params.camera.normalize_camera_cuts,
            )?;
        }
        for material in [&film, &print] {
            if crate::profile_illuminant::spectrum(&material.info.viewing_illuminant).is_none() {
                return Err(format!(
                    "unknown viewing illuminant {:?} on {}",
                    material.info.viewing_illuminant,
                    material.info.stock.as_deref().unwrap_or("unnamed profile"),
                ));
            }
        }
        let method = params.settings.rgb_to_raw_method.as_str();
        let front_illuminant = if method == "arctic2026beta04" {
            "D65".to_string()
        } else {
            film.info.reference_illuminant.clone()
        };
        if params.settings.apply_hanatos2025_adaptation_surface && !film.has_hanatos_surface() {
            return Err("film has no supported Hanatos adaptation surface (expected three finite 15-coefficient rows)".into());
        }
        let spectra = match method {
            "hanatos2025" => Some(spectral_service::load_spectra_lut(data_dir)?),
            "arctic2026beta04" => Some(spectral_service::load_arctic2026beta04_lut(data_dir)?),
            "mallett2019" => None,
            other => return Err(format!("unsupported rgb_to_raw_method: {other:?}")),
        };
        let build_camera = |response: &[[f64; 3]]| -> Result<_, String> {
            let Some(spectra) = &spectra else {
                let core = crate::mallett::compute_camera_matrix(
                    response,
                    &sensitivity,
                    ref_illuminant_f64,
                );
                return Ok((None, Some(core)));
            };
            let window = &film.data.hanatos2025_adaptation_window_params;
            let mut lut = if method == "arctic2026beta04" {
                spectral_service::compute_reflectance_tc_lut(spectra, response, ref_illuminant_f64)
            } else if params.settings.apply_hanatos2025_adaptation_window && window.len() >= 4 {
                spectral_service::compute_camera_lut_with_window(
                    spectra,
                    response,
                    &sensitivity,
                    window,
                    ref_illuminant_f64,
                )
            } else {
                spectral_service::compute_tc_lut(spectra, response)
            };
            if params.settings.apply_hanatos2025_adaptation_surface {
                let (x, y) =
                    emulora_math::spectral::illuminant_to_xy(select_illuminant(&front_illuminant));
                spectral_service::apply_hanatos_surface(
                    &mut lut,
                    &film.data.hanatos2025_adaptation_surface_params,
                    emulora_math::spectral::xy_to_tc(x, y),
                );
            }
            let compression = crate::input_gamut::InputGamutCompress::build(
                &params.io.input_gamut_compress.algorithm,
                params.io.input_gamut_compress.knee,
            )?;
            let lut = if compression.is_active() {
                let (x, y) =
                    emulora_math::spectral::illuminant_to_xy(select_illuminant(&front_illuminant));
                compression.remap(&lut, [x, y])
            } else {
                lut
            };
            Ok((Some(lut), None))
        };
        let (tc_lut, mallett_core) = build_camera(&sensitivity)?;

        // Python parity: sensitivities are pre-balanced in the profile so midgray ≈ 1.0.
        // The TC LUT is used unnormalized — Python's `rgb_to_raw_hanatos2025` does NOT scale it.
        // See `spektrafilm/utils/spectral_upsampling.py:rgb_to_raw_hanatos2025` (comment line 373).

        // Compute enlarger illuminant with dichroic filters — f64 for Python parity.
        // c/m/y come from the f64 lookup, shift values are f32 in params.
        let print_illuminant = enlarger::enlarger_filtered_illuminant_f64(
            &params.enlarger.illuminant,
            c_neutral_f64,
            m_neutral_f64 + params.enlarger.m_filter_shift as f64,
            y_neutral_f64 + params.enlarger.y_filter_shift as f64,
        );

        // Midgray sensor raw for the print-exposure normalization — always in
        // sRGB (Python `_rgb_to_film_raw` default), through whichever upsampler
        // is active. `scale` folds the EV compensation for the `_comp` branch.
        let midgray = |lut: Option<&TcLut>,
                       matrix: Option<&[[f64; 3]; 3]>,
                       scale: f64,
                       space: &str|
         -> [f64; 3] {
            if let Some(lut) = lut {
                enlarger::gray_raw_hanatos(
                    lut,
                    select_illuminant(&front_illuminant),
                    params.settings.use_cat16,
                    scale,
                    space,
                )
            } else {
                let core = matrix.expect("one upsampler is always built");
                let m = crate::mallett::film_matrix(core, space);
                let g = 0.184 * scale;
                crate::mallett::apply(&m, [g, g, g])
            }
        };

        let midgray_raw = |scale| midgray(tc_lut.as_ref(), mallett_core.as_ref(), scale, "sRGB");

        // Compute midgray spectral density (gray card through full filming path)
        let density_spectral_midgray =
            enlarger::midgray_density_spectral_from_raw(midgray_raw(1.0), &film, &params);

        // Print sensitivity: Python `sensitivity = np.nan_to_num(10 ** log_sensitivity)` — f64 with NaN→0.
        let print_log_sens = print.log_sensitivity_f64();
        let print_sensitivity: Vec<[f64; 3]> = print_log_sens
            .iter()
            .map(|row| {
                let mut out = [0.0f64; 3];
                for c in 0..3 {
                    let v = 10.0f64.powf(row[c]);
                    out[c] = if v.is_nan() { 0.0 } else { v };
                }
                out
            })
            .collect();

        // Constant enlarger preflash exposure (Python `_compute_raw_preflash`):
        // film base density lit by the preflash-filtered illuminant, integrated
        // against the print sensitivity. Off (→ [0; 3]) unless preflash_exposure > 0.
        let preflash_raw = enlarger::compute_preflash_raw(
            &params.enlarger,
            c_neutral_f64,
            m_neutral_f64,
            y_neutral_f64,
            &film.data.base_density,
            &print_sensitivity,
        );

        // Print exposure normalization — mirror Python's
        // `_compute_exposure_factor_midgray` in
        // `spektrafilm/runtime/stages/printing.py`. There are two
        // candidate factors:
        //   * `factor_midgray`     = 1 / geomean(raw_midgray)
        //   * `factor_midgray_comp`= 1 / geomean(raw_midgray_with_neg_EV)
        // and four flag combinations of
        // `enlarger.normalize_print_exposure` × `enlarger.print_exposure_compensation`.
        //
        // With both flags ON (defaults) and no EV compensation,
        // Python returns `factor_midgray_comp == 1.0`. Rust used to
        // unconditionally apply `factor_midgray` here, which biased
        // the print exposure by ~3% on every render and was the root
        // cause of the residual Python-parity drift in the print stage.
        let factor_midgray = enlarger::compute_exposure_factor(
            &density_spectral_midgray,
            &print_illuminant,
            &print_sensitivity,
        );
        // Python builds `density_spectral_midgray_comp` whenever
        // `print_exposure_compensation` is on — even when EV == 0, in
        // which case `rgb_midgray_comp = rgb_midgray * 2^0` and so
        // `factor_midgray_comp == factor_midgray`. We have to mirror
        // that (NOT short-circuit to 1.0) because the
        // `factor_midgray_comp` branch is what gets returned by default.
        let factor_midgray_comp = if !params.enlarger.print_exposure_compensation {
            1.0
        } else if params.camera.exposure_compensation_ev == 0.0 {
            factor_midgray
        } else {
            // Python: `rgb_midgray_comp = rgb_midgray * 2 ** exposure_compensation_ev`.
            let scale = 2.0f64.powf(params.camera.exposure_compensation_ev as f64);
            let density_spectral_midgray_comp =
                enlarger::midgray_density_spectral_from_raw(midgray_raw(scale), &film, &params);
            enlarger::compute_exposure_factor(
                &density_spectral_midgray_comp,
                &print_illuminant,
                &print_sensitivity,
            )
        };
        let print_exposure_factor = match (
            params.enlarger.normalize_print_exposure,
            params.enlarger.print_exposure_compensation,
        ) {
            (true, true) => factor_midgray_comp,
            (true, false) => factor_midgray,
            (false, true) => factor_midgray_comp / factor_midgray,
            (false, false) => 1.0,
        };

        let print_exposure_factor =
            print_exposure_factor * grade_pack.map_or(1.0, |pack| pack.exposure);

        // Keep the enlarger calibrated to the bare stock. Apply the lens
        // transmission only to the camera response consumed by CPU and GPU.
        let (tc_lut, mallett_core, filter_factor_ev) = if !filter.has_glass() {
            (tc_lut, mallett_core, 0.0)
        } else {
            let filtered: Vec<_> = sensitivity
                .iter()
                .zip(&film.data.wavelengths)
                .map(|(s, &nm)| s.map(|v| v * filter.transmission(nm)))
                .collect();
            let (mut lut, mut matrix) = build_camera(&filtered)?;
            let space = &params.io.input_color_space;
            let bare_gray = midgray(tc_lut.as_ref(), mallett_core.as_ref(), 1.0, space)[1];
            let filtered_gray = midgray(lut.as_ref(), matrix.as_ref(), 1.0, space)[1];
            let factor = bare_gray / filtered_gray;
            if !factor.is_finite() || factor <= 0.0 {
                return Err("camera filter has no usable neutral exposure for this film".into());
            }
            if params.camera.compensate_filter {
                if let Some(lut) = &mut lut {
                    lut.data.iter_mut().for_each(|v| *v *= factor);
                }
                if let Some(matrix) = &mut matrix {
                    matrix.iter_mut().flatten().for_each(|v| *v *= factor);
                }
            }
            (lut, matrix, factor.log2())
        };

        tracing::info!(
            method = params.settings.rgb_to_raw_method,
            lut_size = tc_lut.as_ref().map_or(0, |l| l.size),
            film = film.info.stock.as_deref().unwrap_or("unknown"),
            print_exposure_factor = print_exposure_factor,
            "pipeline calibrated"
        );

        let output_gamut = crate::gamut_compression::OutputGamutCompress::build_checked(
            &params.io.output_gamut_compress,
            &params.io.output_color_space,
        )?;
        let calibration = CalibrationInputs::from_params(
            &params,
            neutral_cmy_f64.is_some(),
            print.data.paper_grades.is_some(),
        );
        let mut pipeline = Self {
            negative_hue: None,
            film,
            print,
            params,
            tc_lut,
            mallett_core,
            front_illuminant,
            filter_factor_ev,
            print_exposure_factor,
            print_illuminant,
            preflash_raw,
            output_gamut,
            stock_defaults: None,
            calibration: Some(calibration),
            calibrated_neutrals: neutral_cmy_f64.map(|v| v.map(|x| x as f32)),
        };
        pipeline.refresh_negative_hue()?;
        Ok(pipeline)
    }

    fn hue_requested(&self) -> bool {
        self.params.print_render.negative_hue
            && !self.params.io.scan_film
            && self.film.is_negative()
            && self.film.is_color()
            && self.print.is_color()
            && !self.print.is_positive()
    }

    fn refresh_negative_hue(&mut self) -> Result<(), String> {
        if self.hue_requested() {
            if !self.supports_hue_output() {
                return Err(
                    "negative hue currently supports sRGB output and zero enlarger Y/M shifts"
                        .into(),
                );
            }
            let key = HueCalibration::new(&self.params);
            if self
                .negative_hue
                .as_ref()
                .is_none_or(|(saved, _)| *saved != key)
            {
                self.negative_hue = Some((key, std::sync::Arc::new(self.prepare_negative_hue()?)));
            }
        }
        Ok(())
    }

    fn supports_hue_output(&self) -> bool {
        self.params.io.output_color_space == "sRGB"
            && self.params.enlarger.y_filter_shift == 0.0
            && self.params.enlarger.m_filter_shift == 0.0
    }

    fn active_negative_hue(&self) -> Option<&emulora_gpu::NegativeHue> {
        self.negative_hue
            .as_ref()
            .filter(|_| self.hue_requested())
            .map(|(_, k)| k.as_ref())
    }

    fn prepare_negative_hue(&self) -> Result<emulora_gpu::NegativeHue, String> {
        let mut p = self.params.clone();
        let (input, ab, valid) = crate::negative_hue::sheet();
        p.io.input_color_space = "sRGB".into();
        p.camera.auto_exposure = false;
        p.camera.exposure_compensation_ev = 0.0;
        p.camera.lens_blur_um = 0.0;
        p.camera.diffusion_filter.active = false;
        p.film_render.grain.active = false;
        p.film_render.halation.active = false;
        p.film_render.halation.boost_ev = 0.0;
        p.film_render.dir_couplers.diffusion_size_um = 0.0;
        p.film_render.dir_couplers.diffusion_tail_um = 0.0;
        p.film_render.dir_couplers.diffusion_tail_weight = 0.0;
        let cpu = emulora_gpu::cpu_backend::CpuBackend;
        let raw = stages::filming::expose(
            &input,
            &self.film,
            &p,
            &cpu,
            self.tc_lut.as_ref(),
            self.mallett_core.as_ref(),
            select_illuminant(&self.front_illuminant),
            1.0,
        );
        let densities = stages::filming::develop(&raw, &self.film, &p, &cpu);
        let curves = if let Some(model) = self.print.data.density_curves_model.as_ref() {
            crate::print_morph::morph_density_curves(
                &self.print.log_exposure_f64(),
                model,
                &p.print_render.density_curves_morph,
                self.print.is_positive(),
            )
            .map_err(|e| e.to_string())?
        } else {
            self.print.density_curves_f64()
        };
        let faces = crate::negative_hue::faces(&curves)?;
        let dyes: Vec<_> = self
            .print
            .data
            .channel_density
            .iter()
            .map(|r| {
                r.get(..3)
                    .and_then(|row| row.try_into().ok())
                    .ok_or("negative hue requires three paper dye channels")
            })
            .collect::<Result<_, _>>()?;
        let illum = stages::scanning::select_illuminant_f64(&self.print.info.viewing_illuminant);
        use emulora_math::{colorspace, spectral};
        let white = [
            spectral::CMF_X_F64,
            spectral::CMF_Y_F64,
            spectral::CMF_Z_F64,
        ]
        .map(|cmf| cmf.iter().zip(illum).map(|(v, l)| v * l).sum::<f64>());
        let cat = colorspace::chromatic_adaptation_matrix_f64(
            white.map(|v| v / white[1]),
            spectral::colorspace_white_xyz_f64("sRGB"),
        );
        let scanned = cpu.scan_spectral(
            &faces,
            &dyes,
            &self.print.data.base_density,
            illum,
            white[1],
            &cat,
            &colorspace::XYZ_TO_SRGB_F64,
        );
        crate::negative_hue::prepare(
            &self.film,
            p.film_render.density_curve_gamma as f64,
            &densities,
            &ab,
            &valid,
            &scanned,
        )
    }

    /// Convenience for callers that treat render errors as fatal.
    /// Interactive and file-output callers should use `try_process`.
    pub fn process(&self, image: ImageBuf, backend: &dyn ComputeBackend) -> ImageBuf {
        self.try_process(image, backend)
            .expect("film render failed")
    }

    /// Render at the requested working scale. A backend without a resident
    /// path can use the ordinary stages only when they support the request.
    pub fn try_process(
        &self,
        image: ImageBuf,
        backend: &dyn ComputeBackend,
    ) -> Result<ImageBuf, emulora_gpu::OutputError> {
        self.try_process_input(
            std::borrow::Cow::Owned(image),
            backend,
            Default::default(),
            None,
        )
        .map(|(image, _)| image)
    }

    /// Render from a borrowed image at the recipe's working scale.
    pub fn try_process_borrowed(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
    ) -> Result<ImageBuf, emulora_gpu::OutputError> {
        self.try_process_input(
            std::borrow::Cow::Borrowed(image),
            backend,
            Default::default(),
            None,
        )
        .map(|(image, _)| image)
    }

    pub(crate) fn try_process_input(
        &self,
        image: std::borrow::Cow<'_, ImageBuf>,
        backend: &dyn ComputeBackend,
        options: emulora_gpu::FilmRenderOptions<'_>,
        temporal_grain: Option<crate::host::TemporalGrain>,
    ) -> Result<(ImageBuf, bool), emulora_gpu::OutputError> {
        options.check_cancelled()?;
        emulora_gpu::output::validate_rgb_image(&image)?;
        let stage_timings = stage_timings_enabled();
        // Working-resolution rescale (io.upscale_factor) — mirrors Python's
        // ResizingService.crop_and_rescale. Done first so the whole pipeline
        // (and the diffusion-filter kernel size, which scales with the image)
        // runs at the chosen resolution. pixel_size_um is derived per-stage
        // from the image dims, so it follows automatically.
        let t = Instant::now();
        let image = self
            .resized_working(&image)
            .map_or(image, std::borrow::Cow::Owned);
        print_stage_timing(stage_timings, "rescale", t);
        tracing::info!(backend = backend.name(), "pipeline: start");

        // Scanner B&W/slide exposure correction (no-op unless scanner
        // white/black correction is on for a slide or print scan). Computed
        // up front so both the GPU-resident and per-stage paths share it.
        let t = Instant::now();
        let color_ref = crate::color_reference::ColorReference::compute(
            &self.film,
            &self.print,
            &self.params,
            &self.print_illuminant,
            self.print_exposure_factor,
        );
        print_stage_timing(stage_timings, "color_reference", t);

        // GPU fast path: dispatch the whole filming→printing→scanning chain
        // (or filming→scanning when scan_film) as a single GPU command
        // buffer — one upload + one readback total. The wgpu backend runs the
        // extended resident chain, including camera/scanner lens blur,
        // highlight boost, and enlarger diffusion. Backends that do not
        // implement the resident chain return `None` and fall through.
        if let Some(out) = self.run_resident(&image, backend, &color_ref, options)? {
            tracing::info!("pipeline: gpu-resident fast path complete");
            return Ok((out, true));
        }

        let t = Instant::now();
        let log_raw = stages::filming::expose(
            &image,
            &self.film,
            &self.params,
            backend,
            self.tc_lut.as_ref(),
            self.mallett_core.as_ref(),
            select_illuminant(&self.front_illuminant),
            color_ref.filming_exposure_correction,
        );
        print_stage_timing(stage_timings, "filming_expose", t);
        options.check_cancelled()?;
        let output =
            self.finish_log_exposure(&log_raw, backend, &color_ref, stage_timings, temporal_grain);
        options.check_cancelled()?;
        Ok((output, false))
    }

    fn finish_log_exposure(
        &self,
        log_raw: &ImageBuf,
        backend: &dyn ComputeBackend,
        color_ref: &crate::color_reference::ColorReference,
        stage_timings: bool,
        temporal_grain: Option<crate::host::TemporalGrain>,
    ) -> ImageBuf {
        dump_if_env("EMULORA_DUMP_FILM_LOG_RAW", log_raw);
        let t = Instant::now();
        let filmed = stages::filming::develop_with_temporal_grain(
            log_raw,
            &self.film,
            &self.params,
            backend,
            temporal_grain,
        );
        print_stage_timing(stage_timings, "filming_develop", t);
        tracing::info!("pipeline: filming complete");
        dump_if_env("EMULORA_DUMP_FILM_DENSITY", &filmed);

        if self.params.io.scan_film {
            let t = Instant::now();
            let result = stages::scanning::process(
                &filmed,
                &self.film,
                &self.params,
                backend,
                color_ref,
                &self.output_gamut,
            );
            print_stage_timing(stage_timings, "scanning", t);
            tracing::info!("pipeline: scanning complete (film scan)");
            result
        } else {
            let t = Instant::now();
            let printed = stages::printing::process_with_calibration(
                &filmed,
                &self.film,
                &self.print,
                &self.params,
                backend,
                &self.print_illuminant,
                self.print_exposure_factor,
                self.preflash_raw,
                color_ref.printing_exposure_correction,
            );
            print_stage_timing(stage_timings, "printing", t);
            tracing::info!("pipeline: printing complete");
            dump_if_env("EMULORA_DUMP_PRINT_DENSITY", &printed);
            let t = Instant::now();
            let result = stages::scanning::scan_with_negative(
                self.active_negative_hue().map(|k| (k, &filmed)),
                &printed,
                &self.print,
                &self.params,
                backend,
                color_ref,
                &self.output_gamut,
            );
            print_stage_timing(stage_timings, "scanning", t);
            tracing::info!("pipeline: scanning complete");
            result
        }
    }

    /// Run only the GPU-resident path from a borrowed image. This is used by
    /// the live GUI when it has already decided the working resolution, so a
    /// full-resolution preview does not need to deep-clone the loaded image
    /// just to satisfy `process(ImageBuf)`.
    pub fn process_resident_borrowed(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
    ) -> Option<ImageBuf> {
        self.process_resident_with_options(image, backend, Default::default())
            .ok()
            .flatten()
    }

    /// Borrowed resident rendering with request-local source identity and
    /// cancellation. Only the engine determines which film parameters invalidate
    /// its negative-density cache. None still means no resident route exists.
    pub fn process_resident_with_options(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
        options: emulora_gpu::FilmRenderOptions<'_>,
    ) -> Result<Option<ImageBuf>, emulora_gpu::output::OutputError> {
        options.check_cancelled()?;
        emulora_gpu::output::validate_rgb_image(image)?;
        let color_ref = crate::color_reference::ColorReference::compute(
            &self.film,
            &self.print,
            &self.params,
            &self.print_illuminant,
            self.print_exposure_factor,
        );
        self.run_resident(image, backend, &color_ref, options)
    }

    /// Prepare the exact same physical-chain parameters as ordinary rendering
    /// and lend them to a backend-specific output consumer. Hosts can request
    /// RGB16 or same-device output without duplicating the film pipeline.
    /// The input is already at its chosen working resolution, as for
    /// `process_resident_borrowed`; display crops belong after this full chain.
    /// Invalid input returns `None`; use `try_with_resident_params` to retain
    /// the geometry or data-length error.
    pub fn with_resident_params<R>(
        &self,
        image: &ImageBuf,
        consume: impl FnOnce(&emulora_gpu::FilmChainParams<'_>) -> R,
    ) -> Option<R> {
        self.try_with_resident_params(image, consume).ok().flatten()
    }

    /// Checked parameter preparation for scoped output consumers. Rejects empty,
    /// overflowing or malformed RGB input before auto-exposure can index it and
    /// before the consumer can encode or publish any work. A valid input still
    /// returns `Ok(None)` when there is no legacy resident route. Use
    /// `try_with_resident_color_params` for non-sRGB encoding or gamut mapping.
    pub fn try_with_resident_params<R>(
        &self,
        image: &ImageBuf,
        consume: impl FnOnce(&emulora_gpu::FilmChainParams<'_>) -> R,
    ) -> Result<Option<R>, emulora_gpu::output::OutputError> {
        let space = stages::scanning::output_space(&self.params.io.output_color_space);
        if self.requires_output_color_space(space) {
            return Ok(None);
        }
        self.try_with_prepared_params(image, consume)
    }

    /// Prepare a resident render together with its output primaries. Pass the
    /// space to the color-space-aware WgpuBackend methods for wide-gamut output.
    pub fn try_with_resident_color_params<R>(
        &self,
        image: &ImageBuf,
        consume: impl FnOnce(
            &emulora_gpu::FilmChainParams<'_>,
            emulora_math::colorspace::RgbColorSpace,
        ) -> R,
    ) -> Result<Option<R>, emulora_gpu::OutputRequestError> {
        let (space, _) = self.resident_color_route()?;
        Ok(self.try_with_prepared_params(image, |params| consume(params, space))?)
    }

    /// Prepare a single host or device-resident scene for the color-aware
    /// same-device output consumers. Device pixels are never downloaded for
    /// host metering. Supply manual exposure (including any externally metered EV).
    pub fn try_with_scene_color_params<R>(
        &self,
        scene: emulora_gpu::SceneInput<'_>,
        consume: impl FnOnce(
            &emulora_gpu::FilmParams<'_, emulora_gpu::SceneInput<'_>>,
            emulora_math::colorspace::RgbColorSpace,
        ) -> R,
    ) -> Result<Option<R>, emulora_gpu::OutputRequestError> {
        if self.params.camera.auto_exposure && matches!(scene, emulora_gpu::SceneInput::Resident(_))
        {
            return Err(emulora_gpu::OutputRequestError::ResidentAutoExposure);
        }
        let (space, _) = self.resident_color_route()?;
        Ok(self.try_with_prepared_params(&scene, |params| consume(params, space))?)
    }

    pub(crate) fn resident_color_route(
        &self,
    ) -> Result<(emulora_math::colorspace::RgbColorSpace, bool), emulora_gpu::OutputRequestError>
    {
        let space = stages::scanning::output_space(&self.params.io.output_color_space);
        emulora_gpu::OutputRequestError::check_color_output(
            space,
            self.params.io.output_cctf_encoding,
        )?;
        Ok((space, self.tc_lut.is_some() || self.mallett_core.is_some()))
    }

    pub(crate) fn has_highlight_boost(&self) -> bool {
        self.params.film_render.halation.boost_ev != 0.0
    }

    fn try_with_prepared_params<R, I: emulora_gpu::FilmSource>(
        &self,
        image: &I,
        consume: impl FnOnce(&emulora_gpu::FilmParams<'_, I>) -> R,
    ) -> Result<Option<R>, emulora_gpu::OutputError> {
        image.scene().validate()?;
        let border = self.prepare_border_135(image.scene().dimensions())?;
        if self.tc_lut.is_none() && self.mallett_core.is_none() {
            return if border.is_some() {
                Err(emulora_gpu::OutputError::UnsupportedFilmBorder)
            } else {
                Ok(None)
            };
        }
        let color_ref = crate::color_reference::ColorReference::compute(
            &self.film,
            &self.print,
            &self.params,
            &self.print_illuminant,
            self.print_exposure_factor,
        );
        Ok(self.with_gpu_params(image, border, &color_ref, consume))
    }

    fn requires_output_color_space(&self, space: emulora_math::colorspace::RgbColorSpace) -> bool {
        space != emulora_math::colorspace::RgbColorSpace::Srgb
            && (self.params.io.output_cctf_encoding || self.output_gamut.is_perceptual())
    }

    pub(crate) fn prepare_border_135(
        &self,
        dimensions: [u32; 2],
    ) -> Result<Option<emulora_gpu::FilmBorderGpuParams>, emulora_gpu::output::OutputError> {
        if self.params.film_render.negative_silver()
            != self
                .calibration
                .as_ref()
                .and_then(|key| key.negative_bleach)
        {
            return Err(emulora_gpu::OutputError::UnsupportedNegativeBleach);
        }
        if self.hue_requested()
            && (!self.supports_hue_output()
                || self
                    .negative_hue
                    .as_ref()
                    .is_none_or(|(key, _)| *key != HueCalibration::new(&self.params)))
        {
            return Err(emulora_gpu::OutputError::UnsupportedNegativeHue);
        }
        if self.calibration.is_none() && self.params.settings.apply_hanatos2025_adaptation_surface {
            return Err(emulora_gpu::OutputError::SurfaceRequiresSpectral);
        }
        if self.calibration.is_none()
            && !self.params.io.scan_film
            && (self.print.data.paper_grades.is_some()
                || self.params.print_render.paper_grade.is_some())
        {
            return Err(emulora_gpu::OutputError::PaperGradeRequiresSpectral);
        }
        if self.calibration.is_none()
            && (self.params.camera.photographic_filter != CameraFilter::Off
                || self.params.camera.filter_uv[0] != 0.
                || self.params.camera.filter_ir[0] != 0.)
        {
            return Err(emulora_gpu::OutputError::CameraFilterRequiresSpectral);
        }
        if let Some(border) = self.params.border_135 {
            let mut prepared = border.prepare_gpu(dimensions, self.params.camera.film_format_mm)?;
            // Shoulder fog originates on the film side of the lens. The
            // bordered kernel encodes it as neutral input to the same front.
            if let Some(b) = &mut prepared
                && !self.params.camera.compensate_filter
                && self.filter_factor_ev != 0.0
            {
                b.edge_exposure *= self.filter_factor_ev.exp2() as f32;
            }
            return Ok(prepared);
        }
        Ok(None)
    }

    fn resized_working(&self, image: &ImageBuf) -> Option<ImageBuf> {
        resize_working_image(image, self.params.io.upscale_factor)
    }

    fn run_resident(
        &self,
        image: &ImageBuf,
        backend: &dyn ComputeBackend,
        color_ref: &crate::color_reference::ColorReference,
        options: emulora_gpu::FilmRenderOptions<'_>,
    ) -> Result<Option<ImageBuf>, emulora_gpu::OutputError> {
        let border = self.prepare_border_135([image.width, image.height])?;
        let space = stages::scanning::output_space(&self.params.io.output_color_space);
        let out = self
            .with_gpu_params(image, border, color_ref, |params| {
                if self.requires_output_color_space(space) {
                    backend.try_run_film_chain_in_color_space(params, space, options)
                } else {
                    backend.try_run_film_chain_with_options(params, options)
                }
            })
            .transpose()?
            .flatten();
        if out.is_none() && border.is_some() {
            return Err(emulora_gpu::OutputError::UnsupportedFilmBorder);
        }
        Ok(out.map(|out| {
            if backend.resident_chain_applies_post_scan() {
                out
            } else {
                self.apply_post_scan(out)
            }
        }))
    }

    fn prepare_gpu_front<I: emulora_gpu::FilmSource>(
        &self,
        image: &I,
        filming_exposure_correction: f64,
    ) -> Option<emulora_gpu::FrontPass<'_>> {
        if self.tc_lut.is_none() && self.mallett_core.is_none() {
            return None;
        }
        // Bake the exposure scale (auto-exposure × manual EV compensation)
        // into the front-pass matrix. Both upsamplers (hanatos and mallett)
        // are homogeneous in the input RGB, so scaling the matrix is
        // equivalent to scaling the input — saves a separate "scale" compute
        // pass at the head of the chain. Auto-exposure metering itself stays
        // on CPU (~30 ms at 6 MP after the per-row rayon parallelization);
        // the result is a single float that's cheap to roll into the matrix.
        let mut exposure_scale_f64 = 1.0f64;
        if self.params.camera.auto_exposure {
            let emulora_gpu::SceneInput::Host(image) = image.scene() else {
                return None;
            };
            // Borrow back the f32 matrix shape that the CPU metering
            // function expects.
            let rgb_to_xyz_f32 =
                stages::filming::input_colorspace_to_xyz(&self.params.io.input_color_space);
            let ae_ev = stages::filming::measure_autoexposure_ev(
                image,
                &rgb_to_xyz_f32,
                &self.params.camera.auto_exposure_method,
            );
            exposure_scale_f64 *= 2.0f64.powf(ae_ev as f64);
        }
        if self.params.camera.exposure_compensation_ev != 0.0 {
            exposure_scale_f64 *= 2.0f64.powf(self.params.camera.exposure_compensation_ev as f64);
        }
        // B&W/slide filming exposure correction is a linear scale on the raw
        // film exposure (CPU: `raw *= factor` before log10). Since both
        // upsamplers are homogeneous in the input RGB, folding it into the
        // exposure scale is equivalent. 1.0 (no-op) on every path except a
        // corrected slide scan.
        exposure_scale_f64 *= filming_exposure_correction;
        let fold_exposure = |m: &mut [[f64; 3]; 3]| {
            if (exposure_scale_f64 - 1.0).abs() > 1e-9 {
                for row in m.iter_mut() {
                    for v in row.iter_mut() {
                        *v *= exposure_scale_f64;
                    }
                }
            }
        };

        // Front pass: hanatos TC LUT lookup, or the mallett 3×3 matmul
        // (`core · M_cs`, same fold as the CPU `expose` dispatch).
        Some(if let Some(tc_lut) = self.tc_lut.as_ref() {
            let ref_illuminant = select_illuminant(&self.front_illuminant);
            let mut rgb_to_adapted = emulora_math::spectral::build_rgb_to_adapted_xyz(
                &self.params.io.input_color_space,
                ref_illuminant,
                self.params.settings.use_cat16,
            );
            fold_exposure(&mut rgb_to_adapted);
            emulora_gpu::FrontPass::Hanatos2025 {
                tc_lut,
                rgb_to_adapted_xyz: rgb_to_adapted,
            }
        } else {
            let core = self.mallett_core.as_ref()?;
            let mut matrix = crate::mallett::film_matrix(core, &self.params.io.input_color_space);
            fold_exposure(&mut matrix);
            emulora_gpu::FrontPass::Mallett2019 { matrix }
        })
    }

    fn with_gpu_params<R, I: emulora_gpu::FilmSource>(
        &self,
        image: &I,
        border_135: Option<emulora_gpu::FilmBorderGpuParams>,
        color_ref: &crate::color_reference::ColorReference,
        consume: impl FnOnce(&emulora_gpu::FilmParams<'_, I>) -> R,
    ) -> Option<R> {
        let front = self.prepare_gpu_front(image, color_ref.filming_exposure_correction)?;

        // Film density curves: normalized (filming.develop subtracts nanmin).
        let film_log_exp = self.film.log_exposure_f64();
        let film_curves = self.film.density_curves_f64();
        let film_curves_norm =
            emulora_model::density_curves::normalize_density_curves_f64(&film_curves);
        let film_channel_density: Vec<[f64; 3]> = self
            .film
            .data
            .channel_density
            .iter()
            .map(|r| {
                [
                    r.first().copied().unwrap_or(0.0),
                    r.get(1).copied().unwrap_or(0.0),
                    r.get(2).copied().unwrap_or(0.0),
                ]
            })
            .collect();
        let film_base_density = self.film.data.base_density.clone();

        // Print sensitivity (10**log_sensitivity, NaN→0).
        let print_sens: Vec<[f64; 3]> = self
            .print
            .log_sensitivity_f64()
            .iter()
            .map(|row| {
                let mut o = [0.0; 3];
                for c in 0..3 {
                    let v = 10f64.powf(row[c]);
                    o[c] = if v.is_nan() { 0.0 } else { v };
                }
                o
            })
            .collect();
        let print_log_exp = self.print.log_exposure_f64();
        // Print density curves: model-evaluated at gamma 1 whenever the
        // profile carries a fitted `density_curves_model` (identity when the
        // morph is inactive, morphed when active — matching the CPU
        // `develop_print_morph` path); stored RAW curves at the configured
        // gamma only for model-less profiles. Computed once on CPU here so
        // the resident print density pass needs no shader change.
        let morph = &self.params.print_render.density_curves_morph;
        let (print_curves, print_gamma_eff) = match self.print.data.density_curves_model.as_ref() {
            Some(model) => match crate::print_morph::morph_density_curves(
                &print_log_exp,
                model,
                morph,
                self.print.is_positive(),
            ) {
                Ok(curves) => (curves, 1.0),
                Err(e) => {
                    tracing::error!(error = %e, "print-curve model eval failed; using stored curves");
                    (
                        self.print.density_curves_f64(),
                        self.params.print_render.density_curve_gamma as f64,
                    )
                }
            },
            None => (
                self.print.density_curves_f64(),
                self.params.print_render.density_curve_gamma as f64,
            ),
        };
        let print_channel_density: Vec<[f64; 3]> = self
            .print
            .data
            .channel_density
            .iter()
            .map(|r| {
                [
                    r.first().copied().unwrap_or(0.0),
                    r.get(1).copied().unwrap_or(0.0),
                    r.get(2).copied().unwrap_or(0.0),
                ]
            })
            .collect();
        let print_base_density = self.print.data.base_density.clone();

        // Scanning: viewing illuminant + normalization + combined XYZ→RGB
        // matrix. For scan_film we scan the developed film directly, so the
        // viewing illuminant and dye-density wavelength count come from the
        // film, not the print (mirrors the CPU scanning stage, which is
        // handed `self.film` as its profile when scan_film).
        let scan_profile = if self.params.io.scan_film {
            &self.film
        } else {
            &self.print
        };
        let viewing_illu_f32 =
            stages::scanning::select_illuminant(&scan_profile.info.viewing_illuminant);
        let viewing_illu: Vec<f64> = viewing_illu_f32.iter().map(|&v| v as f64).collect();
        let n_wl = if self.params.io.scan_film {
            film_channel_density.len()
        } else {
            print_channel_density.len()
        };
        let scan_norm: f64 = (0..n_wl)
            .map(|i| viewing_illu[i] * emulora_math::spectral::CMF_Y[i] as f64)
            .sum();
        let viewing_white = emulora_math::spectral::illuminant_xyz_f64(viewing_illu_f32);
        let output_white =
            emulora_math::spectral::colorspace_white_xyz_f64(&self.params.io.output_color_space);
        let adapt =
            emulora_math::colorspace::chromatic_adaptation_matrix_f64(viewing_white, output_white);
        let base_xyz_to_rgb =
            stages::scanning::output_space(&self.params.io.output_color_space).xyz_to_rgb();
        let mut scan_xyz_to_rgb = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                scan_xyz_to_rgb[i][j] = base_xyz_to_rgb[i][0] * adapt[0][j]
                    + base_xyz_to_rgb[i][1] * adapt[1][j]
                    + base_xyz_to_rgb[i][2] * adapt[2][j];
            }
        }

        let [width, height] = image.scene().dimensions();
        let pix_um = border_135
            .as_ref()
            .and_then(|border| (border.gate_pitch_um > 0.).then_some(border.gate_pitch_um))
            .unwrap_or_else(|| {
                stages::filming::pixel_size_um(self.params.camera.film_format_mm, width, height)
            });

        // print_exposure_factor × print_exposure, with the B&W printing
        // exposure correction folded in (CPU applies it as a further raw
        // multiply; print_spectral applies the whole product as one
        // normalization). 1.0 except on a corrected print scan.
        let print_exposure_scale =
            self.params.enlarger.print_exposure as f64 * color_ref.printing_exposure_correction;
        let print_norm_factor = self.print_exposure_factor * print_exposure_scale;

        // Halation in the resident chain — only built when the halation
        // stage is active. Mirrors `apply_halation_um`: averages the
        // per-channel µm sigmas, converts to pixel space, and passes the
        // resulting scalars to the shaders.
        let halation = if self.params.film_render.halation.active {
            let h = &self.params.film_render.halation;
            // GPU shaders take f32 — narrow at the boundary.
            let avg_f64 = |a: [f64; 3]| (a[0] + a[1] + a[2]) / 3.0;
            let strength_avg = (avg_f64(h.halation_strength) * h.halation_amount) as f32;
            let a_tot = [
                (h.halation_strength[0] * h.halation_amount) as f32,
                (h.halation_strength[1] * h.halation_amount) as f32,
                (h.halation_strength[2] * h.halation_amount) as f32,
            ];
            Some(emulora_gpu::HalationGpuParams {
                scatter_amount: h.scatter_amount as f32,
                scatter_core_px: (avg_f64(h.scatter_core_um) * h.scatter_spatial_scale
                    / pix_um as f64) as f32,
                scatter_tail_px: (avg_f64(h.scatter_tail_um) * h.scatter_spatial_scale
                    / pix_um as f64) as f32,
                scatter_tail_weight: [
                    h.scatter_tail_weight[0] as f32,
                    h.scatter_tail_weight[1] as f32,
                    h.scatter_tail_weight[2] as f32,
                ],
                halation_amount: h.halation_amount as f32,
                halation_strength_avg: strength_avg,
                halation_a_tot: a_tot,
                halation_first_sigma_px: (avg_f64(h.halation_first_sigma_um)
                    * h.halation_spatial_scale
                    / pix_um as f64) as f32,
                halation_n_bounces: h.halation_n_bounces,
                halation_bounce_decay: h.halation_bounce_decay as f32,
                halation_renormalize: h.halation_renormalize,
            })
        } else {
            None
        };

        // DIR couplers in the resident chain. Mirrors CPU
        // `apply_density_correction`: build the scaled couplers matrix and
        // pre-compute the "density curves before DIR" once. The shader
        // re-interpolates these against `log_raw - correction`.
        // Held in this binding so `&density_curves_0_f64` outlives the
        // backend call.
        let dir_inputs = if self.params.film_render.dir_couplers.active {
            let dir = &self.params.film_render.dir_couplers;
            let matrix = emulora_model::couplers::compute_dir_couplers_matrix(
                dir.gamma_samelayer_rgb,
                dir.gamma_interlayer_r_to_gb,
                dir.gamma_interlayer_g_to_rb,
                dir.gamma_interlayer_b_to_rg,
                dir.inhibition_samelayer,
                dir.inhibition_interlayer,
            );
            let mut matrix_scaled = matrix;
            for row in &mut matrix_scaled {
                for v in row.iter_mut() {
                    *v *= dir.amount;
                }
            }
            let film_curves_f32 = self.film.density_curves_f32();
            let film_log_exp_f32 = self.film.log_exposure_f32();
            let norm_curves_f32 =
                emulora_model::density_curves::normalize_density_curves(&film_curves_f32);
            // Narrow matrix to f32 just for the compute_curves_before_dir helper
            // (which still operates on f32 density curves from the profile).
            let matrix_scaled_f32: [[f32; 3]; 3] = [
                [
                    matrix_scaled[0][0] as f32,
                    matrix_scaled[0][1] as f32,
                    matrix_scaled[0][2] as f32,
                ],
                [
                    matrix_scaled[1][0] as f32,
                    matrix_scaled[1][1] as f32,
                    matrix_scaled[1][2] as f32,
                ],
                [
                    matrix_scaled[2][0] as f32,
                    matrix_scaled[2][1] as f32,
                    matrix_scaled[2][2] as f32,
                ],
            ];
            let density_curves_0_f32 = emulora_model::couplers::compute_curves_before_dir(
                &norm_curves_f32,
                &film_log_exp_f32,
                &matrix_scaled_f32,
                self.film.is_positive(),
            );
            let density_curves_0_f64: Vec<[f64; 3]> = density_curves_0_f32
                .iter()
                .map(|row| [row[0] as f64, row[1] as f64, row[2] as f64])
                .collect();
            let density_max_f32 = emulora_model::density_curves::max_density(&norm_curves_f32);
            Some((
                density_curves_0_f64,
                matrix_scaled,
                density_max_f32,
                pix_um,
                dir.diffusion_size_um,
                dir.diffusion_tail_um,
                dir.diffusion_tail_weight,
                self.film.is_positive(),
                self.params.film_render.density_curve_gamma as f64,
            ))
        } else {
            None
        };
        let dir_couplers = dir_inputs.as_ref().map(|d| {
            // GPU shader path is f32 — narrow at the boundary.
            let matrix_f32: [[f32; 3]; 3] = [
                [d.1[0][0] as f32, d.1[0][1] as f32, d.1[0][2] as f32],
                [d.1[1][0] as f32, d.1[1][1] as f32, d.1[1][2] as f32],
                [d.1[2][0] as f32, d.1[2][1] as f32, d.1[2][2] as f32],
            ];
            emulora_gpu::DirCouplersGpuParams {
                couplers_matrix_scaled: matrix_f32,
                density_max: d.2,
                is_positive: d.7,
                diffusion_size_px: (d.4 / d.3 as f64) as f32,
                diffusion_tail_px: (d.5 / d.3 as f64) as f32,
                diffusion_tail_weight: d.6 as f32,
                density_curves_0: &d.0,
                log_exposure: &film_log_exp,
                gamma_factor: d.8,
            }
        });

        // Grain in the resident chain — same per-channel particle math as
        // `apply_grain_to_density`. The GPU uses normal-approximation
        // sampling; CPU does the same whenever λ > 30 / var > 9, which is
        // the typical regime for ≥ 1 MP images.
        let grain = if self.params.film_render.grain.active {
            let g = &self.params.film_render.grain;
            let pixel_area = pix_um * pix_um;
            let n_sub = g.n_sub_layers.max(1);
            // GPU shaders are f32 — narrow the f64 grain params at the boundary.
            let mut npp = [0.0f32; 3];
            for (particles, &scale) in npp.iter_mut().zip(&g.agx_particle_scale) {
                let particle_area = g.agx_particle_area_um2 * scale;
                *particles = ((pixel_area as f64 / particle_area) / n_sub as f64) as f32;
            }
            let film_curves_f32 = self.film.density_curves_f32();
            let norm_curves_f32 =
                emulora_model::density_curves::normalize_density_curves(&film_curves_f32);
            let dmax_curves = emulora_model::density_curves::max_density(&norm_curves_f32);
            let mut density_max = [0.0f32; 3];
            for c in 0..3 {
                density_max[c] = dmax_curves[c] + g.density_min[c] as f32;
            }
            let layers = if g.gpu_multilayer && g.sublayers_active && !g.monochrome {
                Some(grain_layers::prepare(&self.film, g, pix_um))
            } else {
                None
            };
            Some(emulora_gpu::GrainGpuParams {
                layers,
                density_min: [
                    g.density_min[0] as f32,
                    g.density_min[1] as f32,
                    g.density_min[2] as f32,
                ],
                density_max,
                n_particles_per_pixel: npp,
                grain_uniformity: [
                    g.uniformity[0] as f32,
                    g.uniformity[1] as f32,
                    g.uniformity[2] as f32,
                ],
                n_sub_layers: n_sub,
                base_seed: 0,
                grain_blur: g.blur,
                monochrome: g.monochrome,
            })
        } else {
            None
        };

        // Glare in the resident chain — applied after scan_spectral on the
        // final RGB buffer. Mirrors the CPU lognormal + blur + add. The CPU
        // scanning stage reads `film_render.glare` on the scan_film path and
        // `print_render.glare` on the print path — follow the same choice.
        let glare_params = if self.params.io.scan_film {
            &self.params.film_render.glare
        } else {
            &self.params.print_render.glare
        };
        let glare = if glare_params.active && glare_params.percent > 0.0 {
            let g = glare_params;
            // LogNormal parameters (same derivation as `compute_random_glare_amount`).
            let m = g.percent as f64;
            let s = (g.roughness * g.percent) as f64;
            let sigma2 = (1.0 + (s * s) / (m * m)).ln();
            let sigma = sigma2.sqrt();
            let mu = m.ln() - sigma2 / 2.0;
            // glare_rgb_offset = (XYZ→RGB) · illuminant_xyz / 100.
            let mut illu_xyz = [0.0f64; 3];
            for (i, &illuminant) in viewing_illu[..n_wl].iter().enumerate() {
                illu_xyz[0] += illuminant * emulora_math::spectral::CMF_X[i] as f64;
                illu_xyz[1] += illuminant * emulora_math::spectral::CMF_Y[i] as f64;
                illu_xyz[2] += illuminant * emulora_math::spectral::CMF_Z[i] as f64;
            }
            for value in &mut illu_xyz {
                *value /= scan_norm;
            }
            let mut offset_rgb = [0.0f32; 3];
            for i in 0..3 {
                let v = scan_xyz_to_rgb[i][0] * illu_xyz[0]
                    + scan_xyz_to_rgb[i][1] * illu_xyz[1]
                    + scan_xyz_to_rgb[i][2] * illu_xyz[2];
                offset_rgb[i] = (v / 100.0) as f32;
            }
            Some(emulora_gpu::GlareGpuParams {
                mu: mu as f32,
                sigma: sigma as f32,
                blur_px: g.blur,
                base_seed: 42,
                rgb_offset: offset_rgb,
            })
        } else {
            None
        };

        // Unsharp mask: scanner.unsharp_mask = [sigma, amount].
        let [usm_sigma, usm_amount] = self.params.scanner.unsharp_mask;
        let unsharp = if usm_sigma > 0.0 && usm_amount > 0.0 {
            Some(emulora_gpu::UnsharpGpuParams {
                sigma_px: usm_sigma,
                amount: usm_amount,
            })
        } else {
            None
        };

        let camera_lens_blur_px = if self.params.camera.lens_blur_um > 0.0 {
            Some(self.params.camera.lens_blur_um / pix_um)
        } else {
            None
        };

        let scanner_lens_blur_px = if self.params.scanner.lens_blur > 0.0 {
            Some(self.params.scanner.lens_blur)
        } else {
            None
        };

        let hboost = &self.params.film_render.halation;
        let highlight_boost = if self.has_highlight_boost() {
            Some(emulora_gpu::HighlightBoostGpuParams {
                boost_ev: hboost.boost_ev,
                boost_range: hboost.boost_range,
                protect_ev: hboost.protect_ev,
            })
        } else {
            None
        };

        // Camera diffusion filter plan (downsampled sum-of-Gaussians) for the
        // resident chain. `None` when the filter is a no-op.
        let [raster_width, raster_height] =
            border_135.map_or([width, height], |border| border.canvas);
        let diffusion = if self.params.camera.diffusion_filter.active {
            emulora_model::diffusion::diffusion_gpu_plan(
                &self.params.camera.diffusion_filter.to_model(),
                pix_um as f64,
                raster_width,
                raster_height,
            )
        } else {
            None
        };

        let enlarger_diffusion =
            if !self.params.io.scan_film && self.params.enlarger.diffusion_filter.active {
                emulora_model::diffusion::diffusion_gpu_plan(
                    &self.params.enlarger.diffusion_filter.to_model(),
                    pix_um as f64,
                    raster_width,
                    raster_height,
                )
            } else {
                None
            };

        let params = emulora_gpu::FilmParams {
            negative_bleach: self.film.negative_bleach(&self.params.film_render),
            print_bleach_bypass: if !self.params.io.scan_film && self.print.is_color() {
                self.params.print_render.bleach_bypass
            } else {
                0.0
            },
            negative_hue: self.active_negative_hue(),
            image,
            border_135,
            front,
            film_log_exposure: &film_log_exp,
            film_density_curves_normalized: &film_curves_norm,
            film_gamma: self.params.film_render.density_curve_gamma as f64,
            film_channel_density: &film_channel_density,
            film_base_density: &film_base_density,
            print_illuminant: &self.print_illuminant,
            print_sensitivity: &print_sens,
            print_normalization_factor: print_norm_factor,
            print_log_exposure: &print_log_exp,
            print_density_curves: &print_curves,
            print_gamma: print_gamma_eff,
            print_channel_density: &print_channel_density,
            print_base_density: &print_base_density,
            preflash: self.preflash_raw,
            viewing_illuminant: &viewing_illu,
            scan_normalization: scan_norm,
            scan_xyz_to_rgb: &scan_xyz_to_rgb,
            bw_xyz_remap: color_ref.xyz_remap(),
            scan_film: self.params.io.scan_film,
            halation,
            dir_couplers,
            grain,
            glare,
            gamut: self.output_gamut.gpu_params(),
            unsharp,
            camera_lens_blur_px,
            scanner_lens_blur_px,
            highlight_boost,
            diffusion,
            enlarger_diffusion,
            print_exposure_scale,
            output_cctf_encoding: self.params.io.output_cctf_encoding,
            output_unclamped_linear: self.params.io.unclamped_linear(),
        };
        Some(consume(&params))
    }

    /// After a backend returns linear RGB, apply the output transfer and clip
    /// (the only post-scan op when no scanner blur/unsharp/glare is active).
    fn apply_post_scan(&self, mut rgb: ImageBuf) -> ImageBuf {
        use emulora_math::precision::from_f64;
        use rayon::prelude::*;
        if self.params.io.unclamped_linear() {
            return rgb;
        }
        let zero = from_f64(0.0);
        let one = from_f64(1.0);
        let space = stages::scanning::output_space(&self.params.io.output_color_space);
        let transfer =
            stages::scanning::output_transfer(space, self.params.io.output_cctf_encoding);
        rgb.data.par_iter_mut().for_each(|v| {
            *v = transfer.encode((*v).clamp(zero, one));
        });
        rgb
    }
}

/// Change working resolution with the same filter used by the film pipeline.
/// Borrow the original samples in the default f32 build.
pub fn resize_working_image(image: &ImageBuf, factor: f32) -> Option<ImageBuf> {
    let [new_w, new_h] = working_dimensions(image, factor);
    if [new_w, new_h] == [image.width, image.height] {
        return None;
    }
    #[cfg(not(feature = "precision-f64"))]
    let data = &image.data;
    #[cfg(feature = "precision-f64")]
    let data: Vec<f32> = image
        .data
        .iter()
        .copied()
        .map(emulora_math::precision::to_f32)
        .collect();
    let src = image::ImageBuffer::<image::Rgb<f32>, _>::from_raw(
        image.width,
        image.height,
        data.as_slice(),
    )
    .expect("ImageBuf dims match its data length");
    let dst = image::imageops::resize(&src, new_w, new_h, image::imageops::FilterType::CatmullRom);
    let data = emulora_math::precision::from_f32_vec(dst.into_raw());
    tracing::info!(
        from = format!("{}x{}", image.width, image.height),
        to = format!("{new_w}x{new_h}"),
        "pipeline: rescaled working image"
    );
    Some(ImageBuf::from_data(new_w, new_h, data))
}

pub(crate) fn working_dimensions(image: &ImageBuf, factor: f32) -> [u32; 2] {
    if factor <= 0.0 || (factor - 1.0).abs() < 1e-6 {
        [image.width, image.height]
    } else {
        [
            ((image.width as f32 * factor).round() as u32).max(1),
            ((image.height as f32 * factor).round() as u32).max(1),
        ]
    }
}
