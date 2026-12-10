use std::{path::Path, process::Command};

use emulora_math::{colorspace::RgbColorSpace, precision::TransferFunction};
use emulora_photo_input::{PhotoColor, PhotoFormat, PhotoPixels, load_photo};
use image::ImageDecoder;
use serde_json::json;

fn assert_embedded_profile(path: &Path, expected: &[u8]) {
    let actual = if path.extension().unwrap() == "tiff" {
        use tiff::tags::{Tag, Type, ValueBuffer};
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut decoder = tiff::decoder::Decoder::new(file).unwrap();
        let mut profile = ValueBuffer::empty(Type::UNDEFINED);
        assert!(
            decoder
                .image_ifd()
                .find_tag_buf(Tag::IccProfile, &mut profile)
                .unwrap()
                .is_some()
        );
        assert_eq!(profile.data_type(), Type::UNDEFINED);
        assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
        profile.as_bytes().to_vec()
    } else {
        let mut decoder = image::ImageReader::open(path)
            .unwrap()
            .into_decoder()
            .unwrap();
        decoder.icc_profile().unwrap().unwrap()
    };
    // Profile generation time is the only field that varies per export.
    assert_eq!(actual[..24], expected[..24], "ICC header in {path:?}");
    assert!(actual[36..] == expected[36..], "ICC tags in {path:?}");
}

fn render(input: &Path, output: &Path, recipe: &Path) -> std::process::Output {
    render_command(input, output, recipe).output().unwrap()
}

fn render_command(input: &Path, output: &Path, recipe: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_emulora"));
    command
        .env("EMULORA_BACKEND", "cpu")
        .arg("process")
        .arg(input)
        .arg("--film")
        .arg("kodak_portra_400")
        .arg("--paper")
        .arg("kodak_portra_endura")
        .arg("--data-dir")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
        .arg("--params")
        .arg(recipe)
        .arg("-o")
        .arg(output);
    command
}

#[test]
fn cli_embeds_color_profiles_in_png_jpeg_and_rgb16_tiff() {
    let scratch = tempfile::tempdir().unwrap();
    let input = scratch.path().join("输入 样张.png");
    let recipe = scratch.path().join("settings.json");
    let pixels = [150, 80, 240, 32, 140, 75, 199, 210, 89, 44, 112, 161];
    let p3 = PhotoColor::output("Display P3", true).unwrap();
    PhotoFormat::Png
        .write(&input, p3, 2, 2, PhotoPixels::Rgb8(&pixels))
        .unwrap();
    let read = load_photo(&input).unwrap();
    assert_eq!(read.primaries.color_space(), Some(RgbColorSpace::DisplayP3));
    assert_eq!(read.pixels.width, 2);
    let acescg_input = scratch.path().join("线性 AP1.png");
    PhotoFormat::Png
        .write(
            &acescg_input,
            PhotoColor::output("AP1", false).unwrap(),
            2,
            2,
            PhotoPixels::Rgb8(&pixels),
        )
        .unwrap();

    for space in RgbColorSpace::ALL {
        let input = if space == RgbColorSpace::AcesCg {
            &acescg_input
        } else {
            &input
        };
        let encoded = !space.is_linear_working_space();
        let params = json!({
            "camera": {"auto_exposure": false},
            "io": {
                "output_color_space": space.name(),
                "output_cctf_encoding": encoded,
                "output_gamut_compress": {"algorithm": "off"}
            }
        });
        std::fs::write(&recipe, params.to_string()).unwrap();
        let expected = PhotoColor::output(space.name(), encoded)
            .unwrap()
            .icc_profile()
            .unwrap();
        for extension in ["png", "jpg", "tiff"] {
            let output = scratch
                .path()
                .join(format!("输出 {}.{extension}", space.name()));
            let run = render(input, &output, &recipe);
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_embedded_profile(&output, &expected);
            assert_eq!(
                load_photo(&output).unwrap().primaries.color_space(),
                Some(space)
            );
        }
    }
}

#[test]
fn cli_shared_facade_preserves_vulkan_rgb16_tiff_codes() {
    use emulora_core::{params::RuntimeParams, pipeline::Pipeline, profile::load_profile_by_name};

    let Some(gpu) = emulora_gpu::wgpu_backend::WgpuBackend::new() else {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan required"
        );
        return;
    };
    let scratch = tempfile::tempdir().unwrap();
    let input = scratch.path().join("源图.png");
    let output = scratch.path().join("成片.tiff");
    let recipe = scratch.path().join("settings.json");
    let gradient = image::RgbImage::from_fn(23, 17, |x, y| {
        image::Rgb([
            (5 * x + 23) as u8,
            (8 * y + 31) as u8,
            (4 * x + 5 * y) as u8,
        ])
    });
    gradient.save(&input).unwrap();
    let params = json!({
        "camera": {"auto_exposure": false},
        "film_render": {"grain": {"active": false}},
        "io": {"output_color_space": "Display P3", "output_cctf_encoding": true}
    });
    std::fs::write(&recipe, params.to_string()).unwrap();
    let run = render_command(&input, &output, &recipe)
        .env("EMULORA_BACKEND", "wgpu")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stderr.contains("Backend: wgpu (GPU)"),
        "{stderr}"
    );

    let mut params: RuntimeParams = serde_json::from_value(params).unwrap();
    let photo = load_photo(&input).unwrap();
    params.io.input_color_space = photo.primaries.color_space().unwrap().name().into();
    params.io.input_cctf_decoding = false;
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let film = Pipeline::new_with_spectral(
        load_profile_by_name(&data, "kodak_portra_400").unwrap(),
        load_profile_by_name(&data, "kodak_portra_endura").unwrap(),
        params,
        &data,
    )
    .unwrap();
    let old = film.try_process_borrowed(&photo.pixels, &gpu).unwrap();
    let expected: Vec<u16> = old
        .data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16)
        .collect();
    let file = std::io::BufReader::new(std::fs::File::open(&output).unwrap());
    let mut decoder = tiff::decoder::Decoder::new(file).unwrap();
    assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
    let tiff::decoder::DecodingResult::U16(samples) = decoder.read_image().unwrap() else {
        panic!("expected RGB16");
    };
    assert_eq!(samples, expected);
}

#[test]
fn linear_wide_export_keeps_linear_icc_and_aces_refuses_encoding() {
    let scratch = tempfile::tempdir().unwrap();
    let input = scratch.path().join("sample.png");
    let output = scratch.path().join("linear.tiff");
    let recipe = scratch.path().join("settings.json");
    image::RgbImage::from_pixel(2, 2, image::Rgb([160, 95, 180]))
        .save(&input)
        .unwrap();
    let mut params = json!({
        "camera": {"auto_exposure": false},
        "io": {"output_color_space": "Adobe RGB", "output_cctf_encoding": false}
    });
    std::fs::write(&recipe, params.to_string()).unwrap();
    let run = render(&input, &output, &recipe);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let expected = PhotoColor {
        space: RgbColorSpace::AdobeRgb,
        transfer: TransferFunction::Linear,
    };
    assert_embedded_profile(&output, &expected.icc_profile().unwrap());
    let saved = std::fs::read(&output).unwrap();

    params["io"]["output_cctf_encoding"] = true.into();
    for (name, canonical) in [
        ("ACES2065-1", "ACES2065-1"),
        ("ACEScg", "ACEScg"),
        ("AP1", "ACEScg"),
    ] {
        params["io"]["output_color_space"] = name.into();
        std::fs::write(&recipe, params.to_string()).unwrap();
        let run = render(&input, &output, &recipe);
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains(&format!(
            "{canonical} output is linear and cannot enable CCTF encoding"
        )));
        assert_eq!(std::fs::read(&output).unwrap(), saved);
    }
}

#[test]
fn multiple_exposure_combines_layers_and_embeds_the_selected_icc() {
    let scratch = tempfile::tempdir().unwrap();
    let first = scratch.path().join("第一张 底片.png");
    let second = scratch.path().join("第二张 底片.png");
    let recipe = scratch.path().join("settings.json");
    let profiles = PhotoColor::output("Display P3", true).unwrap();
    for (path, rgb) in [(&first, [45, 56, 85]), (&second, [186, 173, 155])] {
        PhotoFormat::Png
            .write(path, profiles, 16, 16, PhotoPixels::Rgb8(&rgb.repeat(256)))
            .unwrap();
    }
    std::fs::write(
        &recipe,
        r#"{"camera":{"auto_exposure":false},"film_render":{"grain":{"active":false}},"io":{"output_color_space":"Display P3"}}"#,
    )
    .unwrap();
    let single = scratch.path().join("single.png");
    let run = render(&first, &single, &recipe);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let single = load_photo(&single).unwrap().pixels;
    let expected_icc = profiles.icc_profile().unwrap();

    for extension in ["png", "jpg", "tiff"] {
        let output = scratch.path().join(format!("combined.{extension}"));
        let mut command = render_command(&first, &output, &recipe);
        command.arg("--exposure-layer").arg(&second);
        if extension == "tiff" {
            command.args([
                "--exposure-weight",
                "0.25",
                "--exposure-weight",
                "0.75",
                "--iters",
                "2",
            ]);
        }
        let run = command.output().unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_embedded_profile(&output, &expected_icc);
        let combined = load_photo(&output).unwrap().pixels;
        assert_eq!((combined.width, combined.height), (16, 16));
        assert!((combined.data[0] - single.data[0]).abs() > 0.05);
    }

    let repeated = scratch.path().join("three.png");
    let run = render_command(&first, &repeated, &recipe)
        .arg("--exposure-layer")
        .arg(&second)
        .arg("--exposure-layer")
        .arg(&second)
        .args([
            "--exposure-weight",
            "1",
            "--exposure-weight",
            "0",
            "--exposure-weight",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(load_photo(&repeated).unwrap().pixels.data, single.data);
}

#[test]
fn multiple_exposure_rejects_incompatible_inputs_and_incomplete_weights() {
    let scratch = tempfile::tempdir().unwrap();
    let first = scratch.path().join("first.png");
    let wrong_size = scratch.path().join("wrong-size.png");
    let wrong_space = scratch.path().join("wrong-space.png");
    let output = scratch.path().join("output.png");
    let recipe = scratch.path().join("settings.json");
    let srgb = PhotoColor::output("sRGB", true).unwrap();
    let p3 = PhotoColor::output("Display P3", true).unwrap();
    for (path, color, width) in [
        (&first, srgb, 2),
        (&wrong_size, srgb, 1),
        (&wrong_space, p3, 2),
    ] {
        PhotoFormat::Png
            .write(
                path,
                color,
                width,
                2,
                PhotoPixels::Rgb8(&[120; 12][..width as usize * 6]),
            )
            .unwrap();
    }
    std::fs::write(&recipe, "{}").unwrap();

    for (path, args, expected) in [
        (
            &wrong_size,
            &[][..],
            "has dimensions [1, 2], expected [2, 2]",
        ),
        (
            &wrong_space,
            &[][..],
            "has color space Display P3, expected sRGB",
        ),
        (
            &first,
            &["--exposure-weight", "1"][..],
            "supply 2 --exposure-weight values",
        ),
        (
            &first,
            &["--exposure-weight", "NaN", "--exposure-weight", "1"][..],
            "weight must be finite and nonnegative",
        ),
    ] {
        let run = render_command(&first, &output, &recipe)
            .arg("--exposure-layer")
            .arg(path)
            .args(args)
            .output()
            .unwrap();
        assert!(!run.status.success());
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(stderr.contains(expected), "{stderr}");
        assert!(!output.exists());
    }
}
