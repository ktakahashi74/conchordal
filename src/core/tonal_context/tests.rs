use super::*;
fn compare(name: &str, actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let mut max = 0_f64;
    let mut norm = 0_f64;
    for (&a, &b) in actual.iter().zip(expected) {
        if b.is_nan() {
            assert!(a.is_nan());
            continue;
        }
        assert!(a.is_finite());
        max = max.max((a - b).abs());
        norm = norm.max(b.abs());
    }
    println!(
        "{name}: max_abs={max:.16e} ref_peak={norm:.16e} max_rel_peak={:.16e}",
        max / norm
    );
    assert!(max <= tolerance, "{name}: {max} > {tolerance}");
}
#[test]
fn undefined_and_half_life() {
    assert_eq!(pearson(&[1.; W], &[1.; W]), None);
    assert_eq!(pearson(&[f64::NAN; W], &[0.; W]), None);
    let mut p = Pitch::new();
    let mut impulse = [0.; W];
    impulse[0] = 1.;
    p.integrate(impulse);
    for _ in 0..100 {
        p.integrate([0.; W]);
    }
    assert!((p.local[0] - 2_f64.powf(-100. / (FA / STEP as f64 * 0.1))).abs() < 1e-14);
    assert!((p.glob[0] - 2_f64.powf(-100. / (FA / STEP as f64 * 1.5))).abs() < 1e-14);
}

#[test]
fn retained_c_numpy_smoke_and_snapshot_isolation() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!("smoke.json")).unwrap();
    let indices: Vec<usize> = fixture["raw_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let mut model = Model::new(44100);
    let mut frames = Vec::new();
    let mut pcm = Vec::new();
    for n in 0..13230 {
        pcm.push(
            (0.1 * (2. * std::f64::consts::PI * 200. * n as f64 / 44100.).sin() * 32768.).round()
                / 32768.,
        );
    }
    for chunk in pcm.chunks(511) {
        for &x in chunk {
            if let Some(f) = model.push(x) {
                frames.push(f);
            }
        }
    }
    while frames.len() < 18 {
        if let Some(f) = model.push(0.) {
            frames.push(f);
        }
    }
    let expected: Vec<f64> = fixture["pp_first"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    compare(
        "smoke PP",
        &frames[0].pp,
        &expected,
        fixture["tolerance"]["pp"].as_f64().unwrap(),
    );
    let expected: Vec<f64> = fixture["tc"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    compare(
        "smoke TC",
        &frames.iter().map(|f| f.tc.unwrap()).collect::<Vec<_>>(),
        &expected,
        fixture["tolerance"]["tc"].as_f64().unwrap(),
    );
    let mut converter = Resampler::<1>::new(1, 2);
    let mut converted = Vec::new();
    for &x in &pcm {
        if let Some([v]) = converter.push([x]) {
            converted.push((v * 32768.).round() / 32768.);
        }
    }
    let mut ani = Ani::new();
    let mut i = 0;
    let mut captured = Vec::new();
    for x in std::iter::repeat_n(0., 441).chain(converted) {
        if let Some(raw) = ani.tick(x) {
            if indices.contains(&i) {
                captured.extend(raw);
            }
            i += 1;
        }
    }
    let expected: Vec<f64> = fixture["raw"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
        .collect();
    compare("smoke raw", &captured, &expected, 1e-10);
    assert!(model.query(220.).is_none());
    let mut ctx = Model::new(48000);
    for n in 0..12000 {
        ctx.push(0.1 * (2. * std::f64::consts::PI * 220. * n as f64 / 48000.).sin());
    }
    let q = ctx.query(220.).unwrap();
    ctx.query(330.).unwrap();
    assert_eq!(q, ctx.query(220.).unwrap());
    assert_eq!(ctx.n0, 12000);
    ctx.push(f64::NAN);
    assert!(ctx.query(220.).is_none());
}

#[test]
fn input_resampler_positions_past_32_bits_match_a_fresh_origin() {
    // At 48 kHz the input output centre next*q passes 2^32 after about 609 s.
    // Shifting next by 147*m and count by 320*m preserves every tap.
    let m = (1u64 << 32) / (147 * 320) + 1;
    let mut fresh = Resampler::<1>::new(147, 320);
    let mut late = fresh.clone();
    late.count = 320 * m;
    late.next = 147 * m;
    assert!(late.next * 320 > u64::from(u32::MAX));
    let mut outputs = 0;
    for i in 0..8192 {
        let x = [(i as f64 * 0.013).sin()];
        let a = fresh.push(x);
        let b = late.push(x);
        assert_eq!(a.map(|y| y[0].to_bits()), b.map(|y| y[0].to_bits()), "{i}");
        outputs += usize::from(a.is_some());
    }
    assert!(outputs > 3000);
}
