//! The two registered onset perturbations with the selected front end.
use super::*;

#[test]
fn aud_m1_v3_onsets() {
    let (params, geometry) =
        crate::runtime::analysis_runtime_test_core(&crate::config::AppConfig::default(), 48000);
    let hop = geometry.hop;
    let space = geometry.space.clone();
    let peak = compute_roughness_reference(&params, &space).peak;
    let mut scratch =
        PotentialScratch::new(&space, &params.harmonicity_kernel, &params.roughness_kernel);
    let template = ShadowFrontEnd::new(space.clone(), params.fs, 0.25, false, geometry.window)
        .with_statistics(hop, true);
    for complex in [false, true] {
        let kind = if complex { "complex" } else { "real" };
        let mut inputs = [
            vec![Complex32::default(); hop],
            vec![Complex32::default(); hop],
        ];
        for input in &mut inputs {
            input[hop - 1] = Complex32::new(1.0, 0.0);
        }
        if complex {
            inputs[1][hop - 3] = Complex32::new(1e-9, 0.0);
            inputs[1][hop - 2] = Complex32::new(0.0, 1e-9);
        } else {
            let c = template
                .bank
                .centers
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (**a - 7896.57).abs().total_cmp(&(**b - 7896.57).abs()))
                .unwrap()
                .0;
            let pole = template.bank.poles[c];
            for (input, target) in inputs.iter_mut().zip([1000.0_f32, 2000.0]) {
                let theta = TAU * target / params.fs;
                let b = (-theta).sin() / (4.0 * pole.im);
                let a = (-theta).cos() - 4.0 * pole.re * b;
                input[hop - 3] = Complex32::new(1e-9 * b, 0.0);
                input[hop - 2] = Complex32::new(1e-9 * a, 0.0);
            }
        }
        let mut fronts = [template.clone(), template.clone()];
        for frame in 0..40 {
            let mut landscapes = Vec::new();
            for (front, input) in fronts.iter_mut().zip(&inputs) {
                if complex {
                    front.bank.read_complex_hop(input.iter().copied());
                    front.reassign(&params, hop, hop as f32 / params.fs);
                } else {
                    front.process(&input.iter().map(|z| z.re).collect::<Vec<_>>(), &params);
                }
                landscapes.push(evaluate(
                    &front.density_scan,
                    &space,
                    &params,
                    &mut scratch,
                    peak,
                ));
            }
            let mass = fronts[0]
                .density_scan
                .iter()
                .zip(&template.reassignment.du)
                .map(|(d, w)| d * w)
                .sum::<f32>();
            let l1 = fronts[0]
                .density_scan
                .iter()
                .zip(&fronts[1].density_scan)
                .zip(&template.reassignment.du)
                .map(|((a, b), w)| (a - b).abs() * w)
                .sum::<f32>()
                / mass.max(1e-12);
            let errors = field_errors(&landscapes[0], &landscapes[1]);
            let hrc = ["h", "r", "c"]
                .map(|k| errors[k]["max"].as_f64().unwrap())
                .into_iter()
                .fold(0.0_f64, f64::max);
            assert!(
                l1 <= 1e-3 && hrc <= 1e-3,
                "registered onset PCM gate: kind={kind} frame={frame}"
            );
            for input in &mut inputs {
                input.fill(Complex32::default());
            }
        }
    }
}

#[test]
fn aud_m1_v4_state() {
    let (params, geometry) =
        crate::runtime::analysis_runtime_test_core(&crate::config::AppConfig::default(), 48000);
    let hop = geometry.hop;
    let space = geometry.space.clone();
    let peak = compute_roughness_reference(&params, &space).peak;
    let mut scratch =
        PotentialScratch::new(&space, &params.harmonicity_kernel, &params.roughness_kernel);
    let template = ShadowFrontEnd::new(space.clone(), params.fs, 0.25, false, geometry.window)
        .with_statistics(hop, true);
    let mut every = template.clone();
    let mut sparse = template.clone();
    let mut body =
        with_selected_test_frontend(|| SynchronousAnalysis::new(geometry.clone(), &params));
    for frame in 0..32 {
        let pcm: Vec<_> = (0..hop)
            .map(|i| {
                let t = (frame * hop + i) as f64 / f64::from(params.fs);
                (0.1 * (std::f64::consts::TAU * 110.0 * t).cos()
                    + 0.05 * (std::f64::consts::TAU * 150.0 * t + 0.7).cos()) as f32
            })
            .collect();
        every.process(&pcm, &params);
        if frame % 4 == 3 {
            let old = sparse.density_scan.clone();
            sparse.process_body_gap(&pcm, 4, &params);
            body.process_body_gap(&pcm, 4, &params);
            body.recompute_body_score(&params, None);
            let expected = evaluate(&sparse.density_scan, &space, &params, &mut scratch, peak);
            assert_eq!(
                body.landscape.acoustic.harmonicity,
                expected.acoustic.harmonicity
            );
            assert_eq!(
                body.landscape.acoustic.roughness01,
                expected.acoustic.roughness01
            );
            assert_eq!(sparse.bank.energy, every.bank.energy);
            assert_eq!(sparse.bank.correlation, every.bank.correlation);
            assert_eq!(sparse.channel_mass, every.channel_mass);
            let mut q = every.clone();
            q.density_scan.fill(0.0);
            q.reassign(&params, hop, 1000.0);
            let a = (-(hop as f32) / params.fs / (params.tau_ms * 1e-3))
                .exp()
                .powi(4);
            for ((&actual, &previous), &target) in
                sparse.density_scan.iter().zip(&old).zip(&q.density_scan)
            {
                let expected = a * previous + (1.0 - a) * target;
                // Thresholded S6 recurrence flushes bins below DENSITY_FLUSH (16 orders
                // below roughness_ref_eps) to avoid sustained kernel subnormals.
                let bound = (4.0
                    * sparse.bank.centers.len() as f32
                    * f32::EPSILON
                    * (previous.abs() + target.abs()).max(f32::MIN_POSITIVE))
                    + DENSITY_FLUSH;
                assert!(
                    (actual - expected).abs() <= bound,
                    "registered intermittent S6 law"
                );
            }
        } else {
            sparse.skip(&pcm);
            body.skip(&pcm);
        }
    }
    let mut reset = every.clone();
    reset.reset();
    let silence = vec![0.0; hop];
    for frame in 0..geometry.window / hop {
        assert_eq!(
            reset.process(&silence, &params),
            frame + 1 == geometry.window / hop,
            "nfft publication hold"
        );
    }
    let mut mixed = with_selected_test_frontend(|| {
        crate::core::stream::analysis::AnalysisStream::new(params.clone(), geometry.clone())
    });
    for frame in 0..40 {
        let pcm: Vec<_> = (0..hop)
            .map(|i| 0.07 * (TAU * 220.0 * (frame * hop + i) as f32 / params.fs).cos())
            .collect();
        mixed.process(&pcm);
    }
    let mut observer = crate::core::stream::loo::Observer::new(
        crate::core::stream::loo::test_support::voice(2, 0),
        crate::core::stream::loo::test_support::voice_request(false),
        &mixed,
    );
    let mut oracle = mixed.clone();
    let mut maximum_clone_error = 0.0_f32;
    let mut maximum_clone_density_l1 = 0.0_f32;
    for frame in 40..104 {
        let other: Vec<_> = (0..hop)
            .map(|i| 0.07 * (TAU * 220.0 * (frame * hop + i) as f32 / params.fs).cos())
            .collect();
        let own: Vec<_> = (0..hop)
            .map(|i| 0.05 * (TAU * 401.7 * (frame * hop + i) as f32 / params.fs + 0.3).sin())
            .collect();
        let sum: Vec<_> = other.iter().zip(&own).map(|(a, b)| a + b).collect();
        observer.process(&sum, &own);
        let reference = oracle.process(&other);
        let actual = observer.last();
        let kernel = params.consonance_field_kernel();
        for i in 0..space.n_bins() {
            let h = crate::core::float::sanitize01(actual.acoustic.harmonicity[i]);
            let href = crate::core::float::sanitize01(reference.acoustic.harmonicity[i]);
            let r = actual.acoustic.roughness01[i];
            let rref = reference.acoustic.roughness01[i];
            maximum_clone_error = maximum_clone_error
                .max((h - href).abs())
                .max((r - rref).abs())
                .max((kernel.score(h, r) - kernel.score(href, rref)).abs());
        }
        let mass = reference
            .acoustic
            .subjective_intensity
            .iter()
            .zip(&template.reassignment.du)
            .map(|(d, w)| d * w)
            .sum::<f32>();
        let l1 = actual
            .acoustic
            .subjective_intensity
            .iter()
            .zip(&reference.acoustic.subjective_intensity)
            .zip(&template.reassignment.du)
            .map(|((a, b), w)| (a - b).abs() * w)
            .sum::<f32>()
            / mass.max(1e-12);
        maximum_clone_density_l1 = maximum_clone_density_l1.max(l1);
        assert!(
            maximum_clone_error <= 1e-3 && maximum_clone_density_l1 <= 1e-3,
            "cloned pre-birth history PCM gate"
        );
    }
}
