//! Weather snapshots are complete exposures, independent of the previous seek.
use ba_fluid_gpu::{
    FluidError,
    gpu_context::GpuContext,
    precipitation::{
        Bead, DropletMesher, PrecipitationField, RAIN_MANIFEST, RainConfig, RainFrame,
        RainSequence, SurfaceDrops, SurfaceWeather, Wiper,
    },
};
use glam::Vec3;
use std::{fs, path::Path};

fn shot(curvature: f32) -> RainConfig {
    RainConfig {
        drops: 513,
        domain_min: [-1., -1., 0.],
        domain_max: [1., 1., 2.],
        wind: [0., 3.],
        show_streaks: curvature == 0.,
        surface_drops: Some(SurfaceDrops {
            origin: [-0.3, 0., 0.2],
            width_m: 0.6,
            height_m: 0.4,
            curvature,
            count: 129,
            sliding: 23,
            preroll_frames: 2,
            mist: 0.8,
            weather: Some(SurfaceWeather {
                // Odd row stride; the atlas crosses the 64 KiB preflight boundary.
                resolution: [129, 65],
                condensation: 257,
                humidity: 0.95,
                glass_c: 7.,
                wiper: Some(Wiper {
                    pivot_m: [0.3, 0.02],
                    radius_m: [0.03, 0.26],
                    angles_deg: [20., 145.],
                    start_s: 0.08,
                    duration_s: 0.45,
                }),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn check_lenses(surface: &SurfaceDrops, frame: RainFrame) {
    let mesher = DropletMesher::new(GpuContext::acquire().unwrap(), surface).unwrap();
    let full = mesher.mesh_frame(&frame).unwrap();
    for values in [&full.clear, &full.wet] {
        assert_eq!(values.len(), full.positions.len());
        assert!(values.iter().all(|x| (0.0..=1.).contains(x)));
        assert!(values.iter().any(|&x| x > 0.));
    }

    // Isolate the nucleated lenses: regular caps must not satisfy these checks.
    // Uniform traces survive interpolation on this cold, fully fogged pane.
    let mut isolated = frame.clone();
    isolated.beads.fill(Bead::default());
    isolated.traces.fill([0.25, 0.75]);
    let mesh = mesher.mesh_frame(&isolated).unwrap();
    assert!(mesh.path_m.iter().any(|&h| h > 0.));
    assert!(
        mesh.materials.contains(&0) && mesh.materials.contains(&1) && mesh.materials.contains(&3)
    );
    for (face, &material) in mesh.indices.as_chunks::<3>().0.iter().zip(&mesh.materials) {
        for &index in face {
            let i = index as usize;
            let n = Vec3::from(mesh.normals[i]);
            assert!((n.length() - 1.).abs() < 1e-3);
            // The pane is extruded along Z. Its local front normal is the
            // signed radial direction, reducing to -Y on the flat chart.
            let d = Vec3::from(mesh.positions[i]) - Vec3::from(surface.origin);
            let front =
                (Vec3::NEG_Y - d.with_z(0.) * (surface.curvature / surface.width_m)).normalize();
            match material {
                0 => assert!(n.dot(front) > 0.),
                1 => assert!(n.dot(front) < -0.99),
                3 => {
                    assert!(n.dot(front) > 0.99);
                    assert!((mesh.clear[i] - 0.25).abs() < 1e-6);
                    assert!((mesh.wet[i] - 0.75).abs() < 1e-6);
                }
                _ => panic!("unexpected condensation material {material}"),
            }
        }
    }
    assert!(mesher.mesh_frame(&frame).unwrap() == full);
}

#[test]
fn partial_bake_matches_cold_replay_repeat_and_rewind_on_plane_and_cylinder() {
    for curvature in [0., -0.75] {
        let cfg = shot(curvature);
        let mut field = PrecipitationField::new(cfg.clone()).unwrap();
        let frames: Vec<_> = (1..=6).map(|n| field.frame(n).unwrap()).collect();
        let late = &frames[5];
        assert_eq!(late.traces.len(), 129 * 65);
        assert_eq!(late.condensation.len(), 257);
        assert!(late.traces.iter().flatten().all(|v| (0.0..=1.).contains(v)));
        assert!(late.traces.iter().any(|t| t[0] > 0.) && late.traces.iter().any(|t| t[1] > 0.));
        assert!(late.traces != frames[2].traces);
        assert!(late.condensation.iter().any(|s| s[2] > 0. && s[3] > 0.));
        assert!(late.condensation != frames[2].condensation);
        let cold = PrecipitationField::new(cfg.clone())
            .unwrap()
            .frame(6)
            .unwrap();
        assert!(cold == *late);

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        RainSequence::bake(&cfg, 3, 6, dir, || false).unwrap();
        let cache = RainSequence::open(dir).unwrap();
        assert_eq!(cache.config, cfg);
        assert_eq!((cache.first, cache.last), (3, 6));
        assert!(cache.load(dir, 2).is_err() && cache.load(dir, 7).is_err());
        for n in [6, 6, 3, 5, 4, 4, 6] {
            let reference = &frames[n as usize - 1];
            assert!(
                field.frame(n).unwrap() == *reference,
                "live seek {n}, curvature {curvature}"
            );
            assert!(
                cache.load(dir, n).unwrap() == *reference,
                "disk seek {n}, curvature {curvature}"
            );
        }
        check_lenses(
            cfg.surface_drops.as_ref().unwrap(),
            cache.load(dir, 6).unwrap(),
        );

        let path = dir.join("rain_0006.bin");
        let bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], b"RN03");
        let fields: Vec<_> = bytes[4..32]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        assert_eq!(
            fields,
            [6, late.streaks.len() as u32, 0, 0, 129, 129 * 65, 257]
        );
        let traces = 32 + late.streaks.len() * 48 + 129 * 64;
        let sites = traces + 129 * 65 * 8;
        assert_eq!(bytes.len(), sites + 257 * 16);
        // Compare bits (including signed zero) against independent live reads.
        let weather = late
            .traces
            .as_flattened()
            .iter()
            .chain(late.condensation.as_flattened());
        assert!(
            bytes[traces..]
                .iter()
                .copied()
                .eq(weather.flat_map(|x| x.to_le_bytes()))
        );
        let layers = cache.summary();
        assert_eq!(
            layers["surface_drops"]["bytes"],
            4 * (129 * 64 + 129 * 65 * 8 + 257 * 16)
        );
        let streaks: usize = frames[2..].iter().map(|f| f.streaks.len()).sum();
        assert_eq!(layers["rain"]["bytes"], 4 * 32 + streaks * 48);

        // Both replacements remain in range. Only the checksum can catch them.
        for offset in [traces, sites] {
            let mut bad = bytes.clone();
            let word = &mut bad[offset..offset + 4];
            let replacement = if word.iter().all(|&b| b == 0) {
                0.25_f32
            } else {
                0.
            };
            word.copy_from_slice(&replacement.to_le_bytes());
            fs::write(&path, bad).unwrap();
            assert!(
                matches!(cache.load(dir, 6), Err(FluidError::InvalidGeometry(msg)) if msg.contains("checksum"))
            );
        }
        assert!(cache.load(dir, 3).unwrap() == frames[2]);
    }
}

// Sign an independent single-frame fixture, including deliberately malformed
// payloads that would otherwise be rejected by the digest alone.
fn seal(dir: &Path, version: u32, config: &str, bytes: &[u8]) {
    fs::write(dir.join("rain_0001.bin"), bytes).unwrap();
    let hash = blake3::hash(bytes);
    let sequence = format!(
        r#"{{"version":{version},"config":{config},"first":1,"last":1,"samples":[{{"streaks":0,"blake3":"{hash}"}}]}}"#
    );
    let digest = blake3::hash(sequence.as_bytes());
    fs::write(
        dir.join(RAIN_MANIFEST),
        format!(r#"{{"sequence":{sequence},"blake3":"{digest}"}}"#),
    )
    .unwrap();
}

#[test]
fn legacy_rn02_surface_digest_and_header_have_no_weather_fields() {
    // Freeze the original compact surface JSON (including field order).
    let surface = concat!(
        r#"{"preset":"glass_rain","origin":[-1.72,4.0,0.0],"tangent_u":[1.0,0.0,0.0],"#,
        r#""tangent_v":[0.0,0.0,1.0],"width_m":3.44,"height_m":2.46,"count":1,"sliding":0,"#,
        r#""min_mm":0.3,"max_mm":2.5,"angle_deg":64.0,"receding_deg":28.0,"advancing_deg":86.0,"#,
        r#""density":1000.0,"tension":0.072,"viscosity":0.001,"wind_gain":0.12,"roughness":0.009,"#,
        r#""mist":0.0,"preroll_frames":4,"subdivisions":16,"curvature":0.0,"glass_contact":false}"#
    );
    let config = serde_json::to_string(&RainConfig::default())
        .unwrap()
        .replace(
            r#""optics":"#,
            &format!(r#""surface_drops":{surface},"optics":"#),
        );
    let mut bytes = [0u8; 24 + 64];
    bytes[..4].copy_from_slice(b"RN02");
    bytes[4] = 1;
    bytes[20] = 1;
    let tmp = tempfile::tempdir().unwrap();
    seal(tmp.path(), 2, &config, &bytes);
    let cache = RainSequence::open(tmp.path()).unwrap();
    assert_eq!(serde_json::to_string(&cache.config).unwrap(), config);
    let frame = cache.load(tmp.path(), 1).unwrap();
    assert_eq!(frame.beads, [Bead::default()]);
    assert!(frame.traces.is_empty() && frame.condensation.is_empty());
}

#[test]
fn rn03_rejects_even_resealed_invalid_weather_records_and_dimensions() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let config = |condensation| {
        let mut cfg = shot(0.);
        let surface = cfg.surface_drops.as_mut().unwrap();
        surface.count = 1;
        surface.sliding = 0;
        surface.weather = Some(SurfaceWeather {
            resolution: [16, 16],
            condensation,
            ..Default::default()
        });
        serde_json::to_string(&cfg).unwrap()
    };
    let mut bytes = vec![0u8; 32 + 64 + 256 * 8];
    bytes[..4].copy_from_slice(b"RN03");
    bytes[4] = 1;
    bytes[20] = 1;
    bytes[24..28].copy_from_slice(&256u32.to_le_bytes());
    seal(dir, 3, &config(0), &bytes);
    let frame = RainSequence::open(dir).unwrap().load(dir, 1).unwrap();
    assert_eq!(frame.traces.len(), 256);
    assert!(frame.condensation.is_empty());
    seal(dir, 2, &config(0), &bytes);
    assert!(RainSequence::open(dir).is_err());

    bytes[28] = 1;
    let site = bytes.len();
    bytes.extend(
        [0.2_f32, 0.1, 0.001, 0.0001]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let config = config(1);
    seal(dir, 3, &config, &bytes);
    assert!(RainSequence::open(dir).unwrap().load(dir, 1).is_ok());

    // The weather configuration itself is covered by the manifest digest.
    let path = dir.join(RAIN_MANIFEST);
    let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    index["sequence"]["config"]["surface_drops"]["weather"]["glass_c"] = 20.into();
    fs::write(path, serde_json::to_vec(&index).unwrap()).unwrap();
    assert!(
        matches!(RainSequence::open(dir), Err(FluidError::InvalidGeometry(msg)) if msg.contains("checksum"))
    );

    for (offset, value) in [
        (24, u32::MAX),
        (28, u32::MAX),
        (96, 1.01f32.to_bits()),
        (100, (-0.1f32).to_bits()),
        (site, f32::NAN.to_bits()),
        (site + 4, 0.5f32.to_bits()),
        (site + 8, 0),  // radius without volume
        (site + 12, 0), // volume without a radius
        (site + 12, 0.001f32.to_bits()),
    ] {
        let mut bad = bytes.clone();
        bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        seal(dir, 3, &config, &bad);
        assert!(
            RainSequence::open(dir).unwrap().load(dir, 1).is_err(),
            "offset {offset}"
        );
    }
    seal(dir, 3, &config, &bytes[..site]);
    assert!(RainSequence::open(dir).unwrap().load(dir, 1).is_err());
}
