use std::fmt::Write as _;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use emulora_core::host::{FrameOutput, FrameSource, RenderSession, Sink};
use emulora_core::params::RuntimeParams;
use emulora_core::pipeline::{ExposureLayer, Pipeline};
use emulora_core::profile;
use emulora_gpu::validate_exposure_layers;
use emulora_math::colorspace::RgbColorSpace;
use emulora_math::image::ImageBuf;
use emulora_photo_input::{PhotoColor, PhotoFormat, PhotoInput, PhotoPixels};

#[derive(Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Emulora physical film emulation engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Process an image through the film simulation pipeline.
    Process {
        /// Input image (linear TIFF, sRGB PNG/JPEG, or a supported camera RAW file).
        input: PathBuf,
        /// Additional exposure image. Repeat to add more layers.
        #[arg(long = "exposure-layer", value_name = "PATH")]
        exposure_layers: Vec<PathBuf>,
        /// Linear exposure multiplier. Repeat once per image, starting with INPUT.
        /// Omit all weights to share exposure equally.
        #[arg(
            long = "exposure-weight",
            value_name = "WEIGHT",
            requires = "exposure_layers"
        )]
        exposure_weights: Vec<f32>,
        /// Output image path.
        #[arg(short, long)]
        output: PathBuf,
        /// Film stock name (e.g. kodak_portra_400).
        #[arg(long)]
        film: String,
        /// Paper stock name (e.g. fujifilm_crystal_archive_typeii).
        /// If omitted and --scan-film is not set, uses the film's target_print.
        #[arg(long)]
        paper: Option<String>,
        /// Scan film directly (skip printing stage).
        #[arg(long)]
        scan_film: bool,
        /// Report print/slide latitude and how much of the rendered photo lies near black or white.
        #[arg(long)]
        latitude: bool,
        /// Print per-stage timing information.
        #[arg(long)]
        timings: bool,
        /// Path to JSON params file for overrides.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Dump the raw f64 output buffer (HxWx3, row-major, channel-interleaved)
        /// after the selected scan output transform, before file quantization.
        #[arg(long)]
        raw_out: Option<PathBuf>,
        /// Run the pipeline N times in the same process. Each iteration is
        /// timed individually so you can see cold-start vs warm-cache speed.
        /// Default: 1 (no repetition).
        #[arg(long, default_value = "1")]
        iters: usize,
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
    /// List available film and paper profiles.
    ListProfiles {
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
    /// Bake the pointwise spectral photo transform as a linear-input 3D CUBE.
    ExportLut {
        /// Film stock name.
        #[arg(long)]
        film: String,
        /// Paper stock name.
        #[arg(long)]
        paper: Option<String>,
        /// Scan film directly instead of printing.
        #[arg(long)]
        scan_film: bool,
        /// Same runtime settings JSON as process.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Points per axis, 2 through 65.
        #[arg(long, default_value = "33")]
        size: u32,
        /// Output .cube file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Path to the data directory.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Process {
            input,
            exposure_layers,
            exposure_weights,
            output,
            film,
            paper,
            scan_film,
            timings,
            latitude,
            params: params_file,
            raw_out,
            iters,
            data_dir,
        } => {
            cmd_process(
                &input,
                &exposure_layers,
                &exposure_weights,
                &output,
                &film,
                paper.as_deref(),
                scan_film,
                timings,
                latitude,
                params_file.as_deref(),
                raw_out.as_deref(),
                iters,
                &data_dir,
            )?;
        }
        Commands::ListProfiles { data_dir } => {
            cmd_list_profiles(&data_dir);
        }
        Commands::ExportLut {
            film,
            paper,
            scan_film,
            params,
            size,
            output,
            data_dir,
        } => {
            cmd_export_lut(
                &film,
                paper.as_deref(),
                scan_film,
                params.as_deref(),
                size,
                &output,
                &data_dir,
            )?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_process(
    input: &Path,
    exposure_paths: &[PathBuf],
    exposure_weights: &[f32],
    output: &Path,
    film_name: &str,
    paper_name: Option<&str>,
    scan_film: bool,
    show_timings: bool,
    latitude: bool,
    params_file: Option<&Path>,
    raw_out: Option<&Path>,
    iters: usize,
    data_dir: &Path,
) -> Result<()> {
    let total_start = Instant::now();
    let exposure_count = 1 + exposure_paths.len();
    ensure!(
        exposure_weights.is_empty() || exposure_weights.len() == exposure_count,
        "supply {exposure_count} --exposure-weight values (one per image, starting with INPUT), or omit them all"
    );

    let (film, print, mut params) =
        load_recipe(data_dir, film_name, paper_name, scan_film, params_file)?;

    let t = Instant::now();
    let photo = emulora_photo_input::load_photo(input)?;
    let extra_photos = load_extra_exposures(exposure_paths, &photo, &params.io.input_color_space)?;
    if let Some(space) = photo.primaries.color_space() {
        params.io.input_color_space = space.name().into();
        params.io.input_cctf_decoding = false;
    }
    let image = photo.pixels;
    let layers = if extra_photos.is_empty() {
        None
    } else {
        let equal_weight = 1.0 / exposure_count as f32;
        let layers: Vec<_> = std::iter::once(&image)
            .chain(extra_photos.iter().map(|photo| &photo.pixels))
            .enumerate()
            .map(|(i, image)| ExposureLayer {
                image,
                weight: exposure_weights.get(i).copied().unwrap_or(equal_weight),
            })
            .collect();
        validate_exposure_layers(layers.iter().copied())?;
        Some(layers)
    };
    eprintln!(
        "Image loaded: {}x{} ({} MP), {} ms",
        image.width,
        image.height,
        (image.pixel_count() as f64 / 1e6 * 10.0).round() / 10.0,
        t.elapsed().as_millis()
    );

    // Select backend
    let session = RenderSession::standalone();
    eprintln!("Backend: {}", session.backend().name());

    // Calibrate the spectral method selected by this recipe.
    let t = Instant::now();
    let pipeline = Pipeline::new_with_spectral(film, print, params, data_dir)
        .map_err(anyhow::Error::msg)
        .context("initializing spectral photo pipeline")?;
    let process_borrowed = || -> Result<ImageBuf> {
        let source = layers
            .as_deref()
            .map_or(FrameSource::Single(&image), FrameSource::Exposures);
        let (output, _) = session
            .plan(&pipeline, source, Sink::Float, Default::default())?
            .render()?;
        let FrameOutput::Float(image) = output else {
            unreachable!("float sink")
        };
        Ok(image)
    };
    let diagnostic = if latitude {
        if layers.is_some() {
            eprintln!(
                "With multiple exposure, latitude scene data describes INPUT and output data describes the combined image."
            );
        }
        let medium = pipeline
            .measure_latitude(session.backend())
            .map_err(anyhow::Error::msg)?;
        let placement = medium
            .place_scene(&image, &pipeline.params)
            .map_err(anyhow::Error::msg)?;
        Some((medium, placement))
    } else {
        None
    };
    let result = if iters > 1 {
        // Warm-cache bench: process the image `iters` times in the same backend
        // instance. The first iteration pays shader-compile cost; subsequent ones
        // hit the cache and reflect "GUI live preview" performance.
        let mut last = process_borrowed()?;
        let iter1_ms = t.elapsed().as_millis();
        eprintln!("Pipeline (iter 1): {} ms (cold)", iter1_ms);
        for i in 2..=iters {
            let ti = Instant::now();
            last = process_borrowed()?;
            eprintln!(
                "Pipeline (iter {}): {} ms (warm)",
                i,
                ti.elapsed().as_millis()
            );
        }
        last
    } else {
        let r = process_borrowed()?;
        eprintln!("Pipeline: {} ms", t.elapsed().as_millis());
        r
    };

    if let Some((medium, scene)) = diagnostic {
        let output = medium
            .measure_output(&result, &pipeline.params)
            .map_err(anyhow::Error::msg)?;
        if output.sampled > 0 {
            let percent = 100.0 / output.sampled as f64;
            eprintln!(
                "Film latitude {:+.2} to {:+.2} EV. Rendered samples near black: {:.2}%, near white: {:.2}%.",
                medium.shadow_ev,
                medium.highlight_ev,
                output.below_shadow as f64 * percent,
                output.above_highlight as f64 * percent,
            );
        }
        eprintln!(
            "Latitude: {}",
            serde_json::json!({
                "shadow_ev": medium.shadow_ev, "highlight_ev": medium.highlight_ev,
                "black_y": medium.black_y, "white_y": medium.white_y, "scene": scene, "output": output,
            })
        );
    }
    // Save output
    let t = Instant::now();
    let color = PhotoColor::output(
        &pipeline.params.io.output_color_space,
        pipeline.params.io.output_cctf_encoding,
    )?;
    save_image(&result, output, color)?;
    eprintln!(
        "Saved: {} ({}x{}), {} ms",
        output.display(),
        result.width,
        result.height,
        t.elapsed().as_millis()
    );

    // Optional raw f64 dump for bit-exact parity comparison.
    if let Some(p) = raw_out {
        use std::io::Write;
        let buf: Vec<f64> = result.data.iter().map(|&v| v as f64).collect();
        let bytes = bytemuck_cast_f64_to_bytes(&buf);
        let mut f = std::fs::File::create(p)
            .with_context(|| format!("creating raw_out file: {}", p.display()))?;
        f.write_all(bytes)?;
        eprintln!("raw f64 buffer: {} ({} values)", p.display(), buf.len());
    }

    if show_timings {
        eprintln!("Total: {} ms", total_start.elapsed().as_millis());
    }

    Ok(())
}

fn load_extra_exposures(
    paths: &[PathBuf],
    first: &PhotoInput,
    recipe_space: &str,
) -> Result<Vec<PhotoInput>> {
    let recipe_space = RgbColorSpace::from_name(recipe_space);
    let first_space = first.primaries.color_space().or(recipe_space);
    paths
        .iter()
        .map(|path| {
            let photo = emulora_photo_input::load_photo(path)
                .with_context(|| format!("loading exposure layer {}", path.display()))?;
            let space = photo.primaries.color_space().or(recipe_space);
            let expected =
                first_space.context("INPUT needs a supported recipe input color space")?;
            let actual = space.with_context(|| {
                format!(
                    "exposure layer {} needs a supported recipe input color space",
                    path.display()
                )
            })?;
            ensure!(
                actual == expected,
                "exposure layer {} has color space {}, expected {} to match INPUT",
                path.display(),
                actual.name(),
                expected.name()
            );
            Ok(photo)
        })
        .collect()
}

fn bytemuck_cast_f64_to_bytes(v: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn cmd_list_profiles(data_dir: &Path) {
    let profiles_dir = data_dir.join("profiles");
    let mut names = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&profiles_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy().to_string();
            if name.ends_with(".json") {
                names.push(name.trim_end_matches(".json").to_string());
            }
        }
    } else {
        eprintln!("Profile directory not found: {}", profiles_dir.display());
        return;
    }
    names.sort();
    for name in &names {
        // Try to load and show the human-readable name
        if let Ok(p) = profile::load_profile_by_name(data_dir, name) {
            let display_name = p.info.name.as_deref().unwrap_or(name);
            let film_type = &p.info.film_type;
            let support = &p.info.support;
            println!("{name:<40} {display_name:<30} ({film_type}, {support})");
        } else {
            println!("{name}");
        }
    }
}

/// Explicit route flags take precedence over a saved recipe. A direct scan
/// uses the film itself as the constructor's second profile, as in the GUI.
fn load_recipe(
    data_dir: &Path,
    film_name: &str,
    paper_name: Option<&str>,
    scan_film: bool,
    params_file: Option<&Path>,
) -> Result<(profile::Profile, profile::Profile, RuntimeParams)> {
    let mut params = if let Some(path) = params_file {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening params file: {}", path.display()))?;
        serde_json::from_reader(std::io::BufReader::new(file))
            .with_context(|| format!("parsing params file: {}", path.display()))?
    } else {
        RuntimeParams::default()
    };
    params.io.scan_film = scan_film || (paper_name.is_none() && params.io.scan_film);
    let film = profile::load_profile_by_name(data_dir, film_name)
        .with_context(|| format!("loading film profile: {film_name}"))?;
    let print = if params.io.scan_film {
        film.clone()
    } else {
        let stock = paper_name.or(film.info.target_print.as_deref()).context(
            "no paper specified and film has no target_print — use --paper or --scan-film",
        )?;
        profile::load_profile_by_name(data_dir, stock)
            .with_context(|| format!("loading print profile: {stock}"))?
    };
    Ok((film, print, params))
}

fn cmd_export_lut(
    film_name: &str,
    paper_name: Option<&str>,
    scan_film: bool,
    params_file: Option<&Path>,
    size: u32,
    output: &Path,
    data_dir: &Path,
) -> Result<()> {
    let (film, print, params) =
        load_recipe(data_dir, film_name, paper_name, scan_film, params_file)?;
    let backend = emulora_gpu::select_backend();
    let mut cube = String::from("# Derived by Emulora from the selected profiles.\n");
    writeln!(
        cube,
        "# Bundled spektrafilm spectral data: Andrea Volpato, https://github.com/andreavolpato/spektrafilm\n\
         # Bundled spectral data license: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"
    )?;
    writeln!(cube, "TITLE \"Emulora spectral photo transform\"")?;
    writeln!(cube, "# Film: {film_name}")?;
    if !params.io.scan_film && print.data.paper_grades.is_some() {
        writeln!(
            cube,
            "# Paper grade: {}",
            params.print_render.paper_grade.unwrap_or_default().label()
        )?;
    }
    if params.camera.photographic_filter != emulora_core::params::CameraFilter::Off {
        writeln!(
            cube,
            "# Measured monochrome response: {:?}, filter compensation: {}",
            params.camera.photographic_filter,
            params.camera.photographic_filter.has_glass() && params.camera.compensate_filter
        )?;
    }
    if params.io.scan_film {
        writeln!(cube, "# Route: direct film scan")?;
    } else {
        writeln!(
            cube,
            "# Route: optical print / {}",
            print
                .info
                .stock
                .as_deref()
                .or(paper_name)
                .unwrap_or("unnamed paper")
        )?;
    }
    writeln!(
        cube,
        "# Input: linear {} [0,1]",
        params.io.input_color_space
    )?;
    writeln!(
        cube,
        "# Output: {}sRGB [0,1]",
        if params.io.output_cctf_encoding {
            "encoded "
        } else {
            "linear "
        }
    )?;
    writeln!(
        cube,
        "# Method: {} / {}",
        params.settings.rgb_to_raw_method,
        backend.name()
    )?;
    writeln!(
        cube,
        "# Omitted: metering, frame highlight boost, halation, grain, glare, spatial DIR, optics, sharpening and geometry. Direct spectral integration."
    )?;
    for meta in
        std::iter::once(&film.metadata).chain((!params.io.scan_film).then_some(&print.metadata))
    {
        for line in [&meta.copyright, &meta.license, &meta.citation]
            .into_iter()
            .flat_map(|s| s.lines())
        {
            writeln!(cube, "# {line}")?;
        }
    }
    writeln!(
        cube,
        "LUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1"
    )?;
    let samples =
        emulora_core::lut_bake::bake_3d_lut(film, print, params, data_dir, size, backend.as_ref())
            .map_err(anyhow::Error::msg)
            .context("baking spectral LUT")?;
    // Publish the whole cube in one rename, including when replacing an
    // existing look or when two exports target the same destination.
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("creating temporary CUBE in {}", parent.display()))?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        writer.write_all(cube.as_bytes())?;
        for rgb in samples.pixels() {
            writeln!(writer, "{:.9} {:.9} {:.9}", rgb[0], rgb[1], rgb[2])?;
        }
        writer.flush()?;
    }
    file.persist(output)
        .with_context(|| format!("publishing CUBE file: {}", output.display()))?;
    eprintln!(
        "LUT saved: {} ({size}³, {})",
        output.display(),
        backend.name()
    );
    Ok(())
}

/// Save an ImageBuf to TIFF (16-bit) or PNG (8-bit).
fn save_image(img: &ImageBuf, path: &Path, color: PhotoColor) -> Result<()> {
    let format = PhotoFormat::from_path(path)?;
    // Preserve the NumPy-compatible rounding for all CLI exports.
    if format == PhotoFormat::Tiff {
        let codes: Vec<u16> = img
            .data
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16)
            .collect();
        format.write(
            path,
            color,
            img.width,
            img.height,
            PhotoPixels::Rgb16(&codes),
        )
    } else {
        let codes: Vec<u8> = img
            .data
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
            .collect();
        format.write(
            path,
            color,
            img.width,
            img.height,
            PhotoPixels::Rgb8(&codes),
        )
    }
}
