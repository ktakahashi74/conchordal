use super::*;
use crate::core::landscape::Landscape;
use crate::core::psycho_state::{compute_roughness_reference, r_pot_scan_to_r_state01_scan};
use crate::core::stream::potentials::PotentialScratch;
use crate::core::stream::synchronous::SynchronousAnalysis;
use serde_json::{Value, json};
use std::path::PathBuf;

// Keep the historical beta comparisons independent of the production grid.
pub(super) fn prototype_core(
    habituation: bool,
) -> (
    LandscapeParams,
    crate::core::stream::analysis::AnalysisGeometry,
) {
    use crate::core::harmonicity_kernel::HarmonicityKernel;

    let mut config = crate::config::AppConfig::default();
    config.psychoacoustics.habituation.enabled = habituation;
    let (mut params, mut geometry) = crate::runtime::analysis_runtime_test_core(&config, 48000);
    geometry.space = Log2Space::new(55.0, 8000.0, 96);
    // H caches grid coordinates; R geometry and references are built by each caller.
    params.harmonicity_kernel =
        HarmonicityKernel::new(&geometry.space, params.harmonicity_kernel.params);
    (params, geometry)
}

#[test]
fn filter_response_matches_closed_form() {
    let space = Log2Space::new(55.0, 8000.0, 96);
    for beta in [1.0, 0.5, 1.0 / 3.0, 0.25] {
        let bank = Bank::new(&space, 48000.0, 0.25_f64.min(0.75 * beta), beta);
        let mut worst = 0.0_f64;
        for c in 0..bank.centers.len() {
            let center = f64::from(bank.centers[c]);
            let width = beta * 1.0186 * (24.7 + center / 9.265);
            for frequency in [center, center - 0.5 * width, center + width] {
                let mut probe = bank.clone();
                probe.centers = vec![bank.centers[c]];
                probe.poles = vec![bank.poles[c]];
                probe.gains = vec![bank.gains[c]];
                probe.state = std::array::from_fn(|_| vec![Complex32::default()]);
                let radius = (-std::f64::consts::TAU * width / 48000.0).exp();
                let angle = std::f64::consts::TAU * (frequency - center) / 48000.0;
                let expected = ((1.0 - radius)
                    / ((1.0 - radius).powi(2) + 2.0 * radius * (1.0 - angle.cos())).sqrt())
                .powi(4);
                let count = (24.0 * 48000.0 / (std::f64::consts::TAU * width)).ceil() as usize;
                let mut mean = 0.0_f64;
                for n in 0..count + 512 {
                    let phase = std::f64::consts::TAU * frequency * n as f64 / 48000.0;
                    probe.one(Complex32::new(phase.cos() as f32, phase.sin() as f32));
                    if n >= count {
                        mean += f64::from(probe.state[3][0].norm()) / 512.0;
                    }
                }
                let error = (mean / expected - 1.0).abs();
                worst = worst.max(error);
                // Four resonant recurrences amplify f32 rounding by O(1/(1-r)).
                let bound = 32.0 * f64::from(f32::EPSILON) / (1.0 - radius);
                assert!(
                    error <= bound,
                    "channel {c}, f={frequency}, rel={error}, roundoff bound={bound}"
                );
            }
        }
        println!(
            "AUD_M1_CLOSED_FORM {}",
            json!({"beta":beta,"channels":bank.centers.len(),"max_relative_amplitude_error":worst})
        );
    }
}

#[test]
fn reset_clone_and_initial_silence() {
    let (params, geometry) = prototype_core(false);
    let space = geometry.space.clone();
    for beta in [1.0, 0.5, 1.0 / 3.0, 0.25] {
        for analytic in [false, true] {
            let mut front =
                ShadowFrontEnd::new(space.clone(), params.fs, beta, analytic, geometry.window);
            let silence = vec![0.0; geometry.hop];
            assert!(
                front.process(&silence, &params),
                "initial silence remains observed"
            );
            assert!(front.density_scan.iter().all(|&v| v == 0.0));
            let pcm: Vec<_> = (0..geometry.hop).map(|i| (i % 17) as f32 / 512.0).collect();
            front.process(&pcm, &params);
            let mut birth = front.clone();
            let mut standalone = front.clone();
            for _ in 0..32 {
                let own: Vec<_> = pcm.iter().map(|x| x * 0.25).collect();
                let mix: Vec<_> = pcm.iter().zip(&own).map(|(x, y)| x + y).collect();
                let residual: Vec<_> = mix.iter().zip(own).map(|(x, y)| x - y).collect();
                birth.process(&residual, &params);
                standalone.process(&pcm, &params);
                assert_eq!(birth.density_scan, standalone.density_scan);
                assert_eq!(birth.power_scan, standalone.power_scan);
            }
            front.reset();
            let hops = front.warmup_samples.div_ceil(geometry.hop);
            for hop in 1..=hops {
                assert_eq!(front.process(&silence, &params), hop == hops);
                assert!(front.density_scan.iter().all(|&v| v == 0.0));
            }
        }
    }
}

fn deposit(space: &Log2Space, du: &[f32], out: &mut [f32], frequency: f32, mass: f32) {
    space.assert_scan_len_named(out, "truth_density_scan");
    if frequency < space.fmin || frequency > space.fmax {
        return;
    }
    let position = (frequency.log2() - space.centers_log2[0]) / space.step();
    let lo = (position.floor().max(0.0) as usize).min(out.len() - 1);
    let hi = (lo + 1).min(out.len() - 1);
    let fraction = (position - lo as f32).clamp(0.0, 1.0);
    out[lo] += (1.0 - fraction) * mass / du[lo];
    out[hi] += fraction * mass / du[hi];
}

fn evaluate(
    density: &[f32],
    space: &Log2Space,
    params: &LandscapeParams,
    scratch: &mut PotentialScratch,
    ref_peak: f32,
) -> Landscape {
    space.assert_scan_len_named(density, "subjective_intensity_scan");
    let mut result = Landscape::new(space.clone());
    result
        .acoustic
        .subjective_intensity
        .copy_from_slice(density);
    scratch.compute_shape(
        density,
        space,
        (&params.harmonicity_kernel, &params.roughness_kernel),
        params.roughness_ref_eps.max(1e-12),
        &mut result.acoustic.harmonicity,
        &mut result.acoustic.roughness_shape_raw,
    );
    r_pot_scan_to_r_state01_scan(
        &result.acoustic.roughness_shape_raw,
        ref_peak,
        params.roughness_k,
        &mut result.acoustic.roughness01,
    );
    result.set_analysis_metadata(
        params.roughness_kernel.params,
        params.harmonicity_kernel.params,
        params.consonance_field_kernel(),
        params.roughness_k,
        ref_peak,
        params.roughness_ref_eps,
    );
    result.recompute_consonance(params);
    result
}

fn field_errors(actual: &Landscape, truth: &Landscape) -> Value {
    let pairs = [
        (
            &actual.acoustic.harmonicity01,
            &truth.acoustic.harmonicity01,
        ),
        (&actual.acoustic.roughness01, &truth.acoustic.roughness01),
        (
            &actual.acoustic.consonance_field_score,
            &truth.acoustic.consonance_field_score,
        ),
        (
            &actual.acoustic.consonance_field_level,
            &truth.acoustic.consonance_field_level,
        ),
    ];
    let metrics: Vec<_> = pairs
        .into_iter()
        .map(|(a, b)| {
            let l1 = a
                .iter()
                .zip(b)
                .map(|(x, y)| f64::from((x - y).abs()))
                .sum::<f64>();
            let maximum = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            json!({"l1":l1,"mean_l1":l1/a.len() as f64,"max":maximum})
        })
        .collect();
    json!({"h":metrics[0],"r":metrics[1],"c":metrics[2],"level":metrics[3]})
}

#[test]
fn skipped_body_hops_preserve_filter_history() {
    let (params, geometry) = prototype_core(false);
    for beta in [1.0, 0.5, 1.0 / 3.0, 0.25] {
        for analytic in [false, true] {
            let mut every = ShadowFrontEnd::new(
                geometry.space.clone(),
                params.fs,
                beta,
                analytic,
                geometry.window,
            );
            let mut sparse = every.clone();
            for frame in 0..32 {
                let pcm: Vec<_> = (0..geometry.hop)
                    .map(|i| {
                        let t = (frame * geometry.hop + i) as f64 / 48000.0;
                        (0.1 * (std::f64::consts::TAU * (110.0 + frame as f64) * t).sin()) as f32
                    })
                    .collect();
                every.process(&pcm, &params);
                if frame % 4 == 3 {
                    let before = sparse.density_scan.clone();
                    sparse.process_body_gap(&pcm, 4, &params);
                    let mut raw = every.clone();
                    raw.density_scan.fill(0.0);
                    raw.reassign(&params, pcm.len(), 1000.0);
                    let a = (-(pcm.len() as f32) / params.fs / (params.tau_ms * 1e-3))
                        .exp()
                        .powi(4);
                    for ((&actual, &old), &q) in sparse
                        .density_scan
                        .iter()
                        .zip(&before)
                        .zip(&raw.density_scan)
                    {
                        let expected = a * old + (1.0 - a) * q;
                        // Allow the consumer-derived DENSITY_FLUSH cutoff below 1e-28.
                        let roundoff = (4.0
                            * sparse.bank.centers.len() as f32
                            * f32::EPSILON
                            * (old.abs() + q.abs()).max(f32::MIN_POSITIVE))
                            + DENSITY_FLUSH;
                        assert!(
                            (actual - expected).abs() <= roundoff,
                            "body S6 intermittent law"
                        );
                    }
                    assert_eq!(sparse.bank.state, every.bank.state);
                    assert_eq!(sparse.bank.previous, every.bank.previous);
                    assert_eq!(sparse.bank.energy, every.bank.energy);
                    assert_eq!(sparse.bank.correlation, every.bank.correlation);
                    assert_eq!(sparse.channel_power, every.channel_power);
                    assert_eq!(sparse.channel_mass, every.channel_mass);
                } else {
                    sparse.skip(&pcm);
                }
            }
        }
    }
}

#[test]
fn onset_and_roundoff_floor_use_existing_pcm_gate() {
    let (params, geometry) = prototype_core(true);
    let hop = geometry.hop;
    let space = geometry.space.clone();
    let ref_peak = compute_roughness_reference(&params, &space).peak;
    let mut scratch =
        PotentialScratch::new(&space, &params.harmonicity_kernel, &params.roughness_kernel);
    for beta in [1.0, 0.5, 1.0 / 3.0, 0.25] {
        for analytic in [false, true] {
            let template =
                ShadowFrontEnd::new(space.clone(), params.fs, beta, analytic, geometry.window);
            let c = template
                .bank
                .centers
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (**a - 7896.57).abs().total_cmp(&(**b - 7896.57).abs()))
                .unwrap()
                .0;
            let pole = template.bank.poles[c];
            let mut outputs = Vec::new();
            for target in [1000.0_f32, 2000.0] {
                let theta = TAU * target / 48000.0;
                let b = (-theta).sin() / (4.0 * pole.im);
                let a = (-theta).cos() - 4.0 * pole.re * b;
                let mut front = template.clone();
                let mut pcm = vec![0.0; hop];
                pcm[hop - 3] = 1e-9 * b;
                pcm[hop - 2] = 1e-9 * a;
                pcm[hop - 1] = 1.0;
                let mut trace = Vec::new();
                for frame in 0..40 {
                    front.process(&pcm, &params);
                    let landscape =
                        evaluate(&front.density_scan, &space, &params, &mut scratch, ref_peak);
                    trace.push((front.density_scan.clone(), landscape));
                    pcm.fill(0.0);
                    if frame == 39 {
                        break;
                    }
                }
                outputs.push(trace);
            }
            let mut max_density_l1 = 0.0_f32;
            let mut max_hrc = 0.0_f64;
            for (frame, (a, b)) in outputs[0].iter().zip(&outputs[1]).enumerate() {
                let l1 =
                    a.0.iter()
                        .zip(&b.0)
                        .zip(&template.reassignment.du)
                        .map(|((x, y), u)| (x - y).abs() * u)
                        .sum::<f32>();
                let mass =
                    a.0.iter()
                        .zip(&template.reassignment.du)
                        .map(|(x, u)| x * u)
                        .sum::<f32>();
                let errors = field_errors(&a.1, &b.1);
                max_density_l1 = max_density_l1.max(l1 / mass.max(1e-12));
                for kind in ["h", "r", "c"] {
                    max_hrc = max_hrc.max(errors[kind]["max"].as_f64().unwrap());
                }
                assert!(
                    l1 / mass.max(1e-12) <= 1e-3,
                    "H1 density frame {frame}: {l1}/{mass}"
                );
                for kind in ["h", "r", "c"] {
                    assert!(
                        errors[kind]["max"].as_f64().unwrap() <= 1e-3,
                        "H1 {kind} frame {frame}: {errors}"
                    );
                }
            }
            println!(
                "AUD_M1_REAL_ONSET {}",
                json!({"beta":beta,"analytic":analytic,"relative_density_l1":max_density_l1,"max_hrc":max_hrc})
            );
            let mut residue = template;
            for _ in 0..64 {
                let pcm: Vec<_> = (0..hop)
                    .map(|i| 1e-8 * (TAU * 110.0 * i as f32 / 48000.0).sin())
                    .collect();
                residue.process(&pcm, &params);
                assert!(residue.density_scan.iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[test]
fn complex_onset_uses_existing_pcm_gate() {
    let (params, geometry) = prototype_core(true);
    let hop = geometry.hop;
    let space = geometry.space.clone();
    let ref_peak = compute_roughness_reference(&params, &space).peak;
    let mut scratch =
        PotentialScratch::new(&space, &params.harmonicity_kernel, &params.roughness_kernel);
    for beta in [1.0, 0.5, 1.0 / 3.0, 0.25] {
        let template = ShadowFrontEnd::new(space.clone(), params.fs, beta, false, geometry.window);
        let mut traces = Vec::new();
        for perturbed in [false, true] {
            let mut front = template.clone();
            let mut pcm = vec![Complex32::default(); hop];
            pcm[hop - 1] = Complex32::new(1.0, 0.0);
            if perturbed {
                pcm[hop - 3] = Complex32::new(1e-9, 0.0);
                pcm[hop - 2] = Complex32::new(0.0, 1e-9);
            }
            let mut trace = Vec::new();
            for _ in 0..40 {
                front.bank.read_complex_hop(pcm.iter().copied());
                front.reassign(&params, hop, hop as f32 / params.fs);
                let l = evaluate(&front.density_scan, &space, &params, &mut scratch, ref_peak);
                trace.push((front.density_scan.clone(), l));
                pcm.fill(Complex32::default());
            }
            traces.push(trace);
        }
        let mut maximum = 0.0_f64;
        let mut maximum_density = 0.0_f32;
        for (a, b) in traces[0].iter().zip(&traces[1]) {
            let mass =
                a.0.iter()
                    .zip(&template.reassignment.du)
                    .map(|(x, u)| x * u)
                    .sum::<f32>();
            let l1 =
                a.0.iter()
                    .zip(&b.0)
                    .zip(&template.reassignment.du)
                    .map(|((x, y), u)| (x - y).abs() * u)
                    .sum::<f32>()
                    / mass.max(1e-12);
            maximum_density = maximum_density.max(l1);
            let e = field_errors(&a.1, &b.1);
            for k in ["h", "r", "c"] {
                maximum = maximum.max(e[k]["max"].as_f64().unwrap());
            }
        }
        println!(
            "AUD_M1_COMPLEX_ONSET {}",
            json!({"beta":beta,"relative_density_l1":maximum_density,"max_hrc":maximum})
        );
        assert!(
            maximum_density <= 1e-3 && maximum <= 1e-3,
            "complex onset PCM gate"
        );
    }
}

#[test]
fn endpoint_fade_preserves_deposited_mass() {
    let (params, geometry) = prototype_core(true);
    let hop = geometry.hop;
    let mut front = ShadowFrontEnd::new(
        geometry.space.clone(),
        params.fs,
        1.0,
        false,
        geometry.window,
    );
    let last = (front.reassignment.space.n_bins() - 1) as f32;
    for (position, expected, endpoint) in [
        (-2.0, 0.0, 0),
        (-0.5, 0.5, 0),
        (0.0, 1.0, 0),
        (last, 1.0, last as usize),
        (last + 0.5, 0.5, last as usize),
        (last + 2.0, 0.0, last as usize),
    ] {
        let f = (front.reassignment.space.centers_log2[0]
            + position * front.reassignment.space.step())
        .exp2();
        let unit = Complex32::from_polar(1.0, TAU * f / params.fs);
        front.bank.frequency.fill(f);
        for c in 0..front.bank.centers.len() {
            front.bank.energy[c] = 0.01 * front.bank.gain_power(c, unit);
            front.bank.correlation[c] = 0.5 * hop as f32 * front.bank.energy[c] * unit;
        }
        front.density_scan.fill(0.0);
        front.reassign(&params, hop, 1000.0);
        let original: f32 = front.channel_mass.iter().sum();
        let deposited: f32 = front
            .density_scan
            .iter()
            .zip(&front.reassignment.du)
            .map(|(x, u)| x * u)
            .sum();
        let bound = 16.0 * front.bank.centers.len() as f32 * f32::EPSILON;
        assert!(
            (deposited / original - expected).abs() <= bound,
            "endpoint mass fraction at {position}"
        );
        if expected == 0.5 {
            assert!(
                front
                    .density_scan
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| i == endpoint || v == 0.0)
            );
        }
    }
    for f in [-110.0, 0.0] {
        front.bank.frequency.fill(f);
        front.density_scan.fill(0.0);
        front.reassign(&params, hop, 1000.0);
        assert!(front.density_scan.iter().all(|&x| x == 0.0));
    }
}

#[path = "auditory_validation_assay.rs"]
mod a5_validation;

#[path = "auditory_conformance_tests.rs"]
mod a8_conformance;

#[cfg(feature = "profile-alloc")]
#[test]
fn selected_frontend_hop_and_body_skip_allocate_nothing() {
    let (geometry, params) = crate::runtime::body_metabolism_test_core();
    let mut every = ShadowFrontEnd::selected(
        geometry.space.clone(),
        params.fs,
        geometry.hop,
        geometry.window,
    );
    let mut body = every.clone();
    let audio: Vec<_> = (0..geometry.hop)
        .map(|i| 0.1 * (i as f32 * 0.13).sin())
        .collect();
    every.process(&audio, &params);
    body.process(&audio, &params);
    crate::runtime_profile::begin_allocations();
    for frame in 0..64 {
        every.process(&audio, &params);
        if frame % 4 == 3 {
            body.process_body_gap(&audio, 4, &params);
        } else {
            body.skip(&audio);
        }
    }
    let counts = crate::runtime_profile::finish_allocations().unwrap();
    assert_eq!((counts.count, counts.bytes), (0, 0));
    println!("AUD_M2_FRONTEND_ALLOC {counts:?}");
}

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[test]
fn filterbank_lanes_match_scalar_bits_on_selected_simd_levels() {
    use fearless_simd::{Level, Simd};
    fn bits(bank: &Bank) -> Vec<u32> {
        let complex = bank
            .state
            .iter()
            .flatten()
            .chain(&bank.previous)
            .chain(&bank.correlation);
        complex
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .chain(bank.energy.iter().map(|e| e.to_bits()))
            .collect()
    }
    fn run<S: Simd>(simd: S, mut bank: Bank, hops: &[Vec<Complex32>]) -> Vec<u32> {
        for hop in hops {
            bank.input.clear();
            bank.input.extend_from_slice(hop);
            simd.vectorize(|| bank.read_lanes(simd));
        }
        bits(&bank)
    }
    let space = Log2Space::new(55., 8000., 96);
    let bank = AuditoryFrontEnd::selected(space, 48_000., 512, 16_384).bank;
    let hops: Vec<Vec<Complex32>> = (0..3)
        .map(|h| {
            (0..512)
                .map(|i| {
                    let t = (h * 512 + i) as f32 / 48_000.;
                    match h {
                        0 => Complex32::new((TAU * 440. * t).sin(), 0.3 * (TAU * 97. * t).cos()),
                        1 => Complex32::new(0.2 * (TAU * 3_100. * t).sin(), 0.),
                        _ => Complex32::default(),
                    }
                })
                .collect()
        })
        .collect();
    let mut reference = bank.clone();
    for hop in &hops {
        reference.input.clear();
        reference.input.extend_from_slice(hop);
        reference.read_scalar();
    }
    let expected = bits(&reference);
    let level = Level::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(simd) = level.as_avx2() {
            assert!(run(simd, bank.clone(), &hops) == expected, "avx2");
        }
        if let Some(simd) = level.as_avx512() {
            assert!(run(simd, bank.clone(), &hops) == expected, "avx512");
        }
        // 128-bit levels run the kernel at the register width of wasm SIMD128 and NEON.
        if let Some(simd) = level.as_sse4_2() {
            assert!(run(simd, bank.clone(), &hops) == expected, "sse4.2");
        }
        if let Some(simd) = level.as_sse2() {
            assert!(run(simd, bank.clone(), &hops) == expected, "sse2");
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon() {
        assert!(run(simd, bank.clone(), &hops) == expected, "neon");
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(simd) = level.as_wasm_simd128() {
        assert!(run(simd, bank.clone(), &hops) == expected, "wasm simd128");
    }
    let mut dispatched = bank.clone();
    for hop in &hops {
        dispatched.input.clear();
        dispatched.input.extend_from_slice(hop);
        dispatched.read_dispatched();
    }
    assert!(bits(&dispatched) == expected, "dispatch");
}

#[test]
fn pcb_occupied_scan_matches_full_scan_bits() {
    let fs = 48_000.0;
    let mut reused = statistics::ErbContext::new(fs, 170);
    let mut seed = 0x2545_f491_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for trial in 0..12 {
        let frequencies: Vec<f32> = (0..170).map(|_| 20.0 * 1_200.0f32.powf(next())).collect();
        let power: Vec<f32> = (0..170)
            .map(|c| {
                if (c + trial) % 7 == 0 {
                    0.0
                } else {
                    next() * 1e-3
                }
            })
            .collect();
        reused.prepare(&frequencies, &power);
        let mut fresh = statistics::ErbContext::new(fs, 170);
        fresh.prepare(&frequencies, &power);
        let queries = frequencies
            .iter()
            .copied()
            .chain((0..400).map(|k| 0.5 + k as f32 * 60.0));
        let queries: Vec<f32> = queries.collect();
        let expected: Vec<u32> = queries
            .iter()
            .map(|&query| fresh.power_at(query).to_bits())
            .collect();
        let mut batched = vec![0.0; queries.len()];
        reused.powers_into(&queries, &mut batched);
        assert!(
            batched
                .iter()
                .map(|p| p.to_bits())
                .eq(expected.iter().copied()),
            "{trial}"
        );
        crate::core::for_each_simd_level!(|name, simd| {
            let mut lanes = vec![0.0; queries.len()];
            simd.vectorize(|| reused.powers_lanes(simd, &queries, &mut lanes));
            assert!(
                lanes
                    .iter()
                    .map(|p| p.to_bits())
                    .eq(expected.iter().copied()),
                "{trial} {name}"
            );
        });
    }
}

#[test]
fn hr2_records_production_band_settling() {
    let space = crate::core::log2space::production_space(48000).unwrap();
    let frontend = AuditoryFrontEnd::selected(space, 48000.0, 512, 16384);
    let settling = frontend.band_settling_samples();
    assert!(settling[0] > 0 && settling[0] < usize::MAX);
    println!(
        "HR2_SETTLING lowest_samples={} lowest_ms={} boxcar_hops={} warmup_samples={}",
        settling[0],
        settling[0] as f64 / 48.0,
        frontend.band_hop_counts()[0],
        frontend.warmup_samples
    );
}

#[test]
fn shadow_skip_without_statistics_matches_process_across_flush_boundary() {
    // Regression for Astra review finding #1: ShadowFrontEnd::skip (no statistics) must
    // apply the exact same BANK_FLUSH_BLOCK cutoff as Bank::read_scalar_observing.
    let (params, geometry) = prototype_core(false);
    let mut processed = ShadowFrontEnd::new(geometry.space.clone(), params.fs, 0.25, false, 1);
    let mut skipped = processed.clone();
    let sample = [1.360_118_5e-13_f32];
    processed.process(&sample, &params);
    processed.process(&sample, &params);
    skipped.skip(&sample);
    skipped.process(&sample, &params);
    assert_eq!(skipped.bank.state, processed.bank.state);
    assert_eq!(skipped.bank.previous, processed.bank.previous);
}

#[test]
fn s6_threshold_crossing_simultaneous_deposit_and_long_silence_stay_bounded() {
    let (params, geometry) = prototype_core(false);
    let hop = geometry.hop;
    let mut front = ShadowFrontEnd::new(
        geometry.space.clone(),
        params.fs,
        0.25,
        false,
        geometry.window,
    )
    .with_statistics(hop, true);
    let tone: Vec<f32> = (0..hop)
        .map(|i| 0.1 * (TAU * 440.0 * i as f32 / params.fs).sin())
        .collect();
    let silence = vec![0.0; hop];
    // Seed a bin just above DENSITY_FLUSH so one silent hop crosses the threshold while
    // another bin receives a simultaneous fresh deposit from `tone`.
    front.density_scan[0] = DENSITY_FLUSH * 1.5;
    let before = front.density_scan.clone();
    front.process(&tone, &params);
    let mut raw = front.clone();
    raw.density_scan.fill(0.0);
    raw.reassign(&params, hop, 1000.0);
    let a = (-(hop as f32) / params.fs / (params.tau_ms * 1e-3)).exp();
    assert_eq!(
        front.density_scan[0], 0.0,
        "crossed bin flushes to exact zero"
    );
    for ((&actual, &old), &q) in front
        .density_scan
        .iter()
        .zip(&before)
        .zip(&raw.density_scan)
    {
        let expected = a * old + (1.0 - a) * q;
        let bound = (4.0
            * front.bank.centers.len() as f32
            * f32::EPSILON
            * (old.abs() + q.abs()).max(f32::MIN_POSITIVE))
            + DENSITY_FLUSH;
        assert!((actual - expected).abs() <= bound);
        assert!(!actual.is_subnormal());
    }
    // Same-bin deposition regression (Astra R2 #3): a decayed bin just below DENSITY_FLUSH
    // plus a fresh deposit in the SAME bin whose sum exceeds DENSITY_FLUSH must survive
    // through `ShadowFrontEnd::reassign` (single post-deposit flush, no pre-deposit zeroing).
    let mut same_bin = ShadowFrontEnd::new(
        geometry.space.clone(),
        params.fs,
        0.25,
        false,
        geometry.window,
    )
    .with_statistics(hop, true);
    let dt = hop as f32 / params.fs;
    let leak = (-dt / (params.tau_ms.max(1.0) * 1e-3)).exp();
    // Place a loud neighbor channel at ~6410 Hz (providing local_power > floor_density)
    // and a tiny channel at a nearby bin whose fresh deposit into its bin is ~9e-29.
    let f_q = 6_410.195_f32;
    let quiet_c = same_bin
        .bank
        .centers
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| (*x - f_q).abs().total_cmp(&(*y - f_q).abs()))
        .unwrap()
        .0;
    let loud_c = (quiet_c + 1).min(same_bin.bank.centers.len() - 1);
    let f_l = same_bin.bank.centers[loud_c];
    same_bin.bank.frequency[quiet_c] = f_q;
    same_bin.bank.frequency[loud_c] = f_l;
    let hops_q = same_bin.bank.statistics.as_ref().unwrap().counts[quiet_c];
    let hops_l = same_bin.bank.statistics.as_ref().unwrap().counts[loud_c];
    let cov_q = same_bin.reassignment.coverage(f_q);
    let cov_l = same_bin.reassignment.coverage(f_l);
    same_bin.bank.correlation[quiet_c] =
        Complex32::new(0.5 * 1.550_184e-30 * (hop * hops_q) as f32 * cov_q, 0.0);
    same_bin.bank.correlation[loud_c] =
        Complex32::new(0.5 * 2.0 * (hop * hops_l) as f32 * cov_l, 0.0);
    // Measure the exact target bin and fresh deposit without prior density.
    let mut probe = same_bin.clone();
    probe.reassign(&params, hop, dt);
    // Compute the exact unthresholded fresh deposit for `quiet_c`.
    let quiet_bin = ((f_q.log2() - geometry.space.centers_log2[0]) / geometry.space.step())
        .clamp(0.0, (geometry.space.n_bins() - 1) as f32)
        .floor() as usize;
    let fresh_contrib = (1.0 - leak)
        * probe.channel_mass[quiet_c]
        * (1.0
            - (((f_q.log2() - geometry.space.centers_log2[0]) / geometry.space.step())
                - quiet_bin as f32))
        / probe.reassignment.du[quiet_bin];
    assert!(
        fresh_contrib > 0.5 * DENSITY_FLUSH && fresh_contrib < DENSITY_FLUSH,
        "expected fresh same-bin deposit in (0.5e-28, 1e-28), got {fresh_contrib:e}"
    );
    // Prior density decays to ~0.9e-28 (< DENSITY_FLUSH), so two-stage flushing would zero
    // both terms; single post-deposit flushing preserves their sum (~1.8e-28 >= DENSITY_FLUSH).
    let old_val = (0.9 * DENSITY_FLUSH) / leak;
    same_bin.density_scan[quiet_bin] = old_val;
    same_bin.reassign(&params, hop, dt);
    let expected_sum = leak * old_val + fresh_contrib;
    assert!(expected_sum >= DENSITY_FLUSH);
    assert!(
        same_bin.density_scan[quiet_bin] >= DENSITY_FLUSH,
        "same-bin sum {expected_sum:e} was erroneously flushed to {}",
        same_bin.density_scan[quiet_bin]
    );
    assert!(
        (same_bin.density_scan[quiet_bin] - expected_sum).abs()
            <= 4.0 * f32::EPSILON * expected_sum
    );
    // Extended silence (4 s) decays all bins to exact zero without subnormals.
    for _ in 0..380 {
        front.process(&silence, &params);
        assert!(front.density_scan.iter().all(|v| !v.is_subnormal()));
    }
    assert!(front.density_scan.iter().all(|&v| v == 0.0));
}

#[test]
fn filterbank_and_density_decay_stay_subnormal_free_and_match_scalar_bits() {
    let (params, geometry) =
        crate::runtime::analysis_runtime_test_core(&crate::config::AppConfig::default(), 48_000);
    let hop = geometry.hop;
    let mut frontend =
        AuditoryFrontEnd::selected(geometry.space.clone(), params.fs, hop, geometry.window);
    let mut power_observer = frontend.power_observer();
    let mut power_scan = vec![0.0_f32; geometry.space.n_bins()];
    let mut scratch = PotentialScratch::new(
        &geometry.space,
        &params.harmonicity_kernel,
        &params.roughness_kernel,
    );
    let (erb, du) = erb_grid(&geometry.space);
    let r_geometry = params
        .roughness_kernel
        .prepare_geometry(&geometry.space, &erb.into());
    let mut h_scan = vec![0.0_f32; geometry.space.n_bins()];
    let mut r_shape = vec![0.0_f32; geometry.space.n_bins()];
    let mut r_raw = vec![0.0_f32; geometry.space.n_bins()];
    let burst: Vec<f32> = (0..hop)
        .map(|i| {
            let t = i as f32 / params.fs;
            0.2 * (TAU * 75.0 * t).sin()
                + 0.15 * (TAU * 440.0 * t).sin()
                + 0.1 * (TAU * 6000.0 * t).sin()
                + if i == 0 { 0.5 } else { 0.0 }
        })
        .collect();
    let silence = vec![0.0; hop];

    for frame in 0..4 {
        let input = if frame < 2 { &burst } else { &silence };
        frontend.process(input, &params);
        power_observer.process(input);
    }

    // Step 10 seconds of silence so every band (including lowest ERB channels),
    // PowerObserver physical power, and density_scan decay cleanly without subnormals.
    for frame in 0..950 {
        frontend.process(&silence, &params);
        frontend.linear_power_scan(&mut power_scan);
        power_observer.process(&silence);
        for stage in &frontend.bank.state {
            assert!(
                stage
                    .iter()
                    .all(|z| !z.re.is_subnormal() && !z.im.is_subnormal()),
                "subnormal bank state at silent frame {frame}"
            );
        }
        assert!(
            frontend
                .bank
                .previous
                .iter()
                .all(|z| !z.re.is_subnormal() && !z.im.is_subnormal()),
            "subnormal previous at silent frame {frame}"
        );
        assert!(
            frontend.bank.energy.iter().all(|v| !v.is_subnormal()),
            "subnormal energy at silent frame {frame}"
        );
        assert!(
            frontend
                .bank
                .correlation
                .iter()
                .all(|z| !z.re.is_subnormal() && !z.im.is_subnormal()),
            "subnormal correlation at silent frame {frame}"
        );
        assert!(
            frontend
                .reassignment
                .deposit_power
                .iter()
                .all(|v| !v.is_subnormal()),
            "subnormal deposit_power at silent frame {frame}"
        );
        assert!(
            frontend
                .reassignment
                .local_power
                .iter()
                .all(|v| !v.is_subnormal()),
            "subnormal local_power at silent frame {frame}"
        );
        assert!(
            power_scan.iter().all(|v| !v.is_subnormal()),
            "subnormal linear_power_scan at silent frame {frame}"
        );
        if let Some(obs_power) = power_observer.power() {
            assert!(
                obs_power.iter().all(|v| !v.is_subnormal()),
                "subnormal PowerObserver power at silent frame {frame}"
            );
        }
        assert!(
            frontend.density_scan.iter().all(|v| !v.is_subnormal()),
            "subnormal density_scan at silent frame {frame}"
        );
        scratch.compute_shape(
            &frontend.density_scan,
            &geometry.space,
            (&params.harmonicity_kernel, &params.roughness_kernel),
            params.roughness_ref_eps,
            &mut h_scan,
            &mut r_shape,
        );
        r_geometry.potential_r_into(&frontend.density_scan, &geometry.space, &du, &mut r_raw);
        assert!(
            h_scan.iter().all(|v| !v.is_subnormal())
                && r_shape.iter().all(|v| !v.is_subnormal())
                && r_raw.iter().all(|v| !v.is_subnormal()),
            "subnormal H/R potential at silent frame {frame}"
        );
    }
    assert!(
        frontend
            .bank
            .state
            .iter()
            .flatten()
            .all(|z| z.re == 0.0 && z.im == 0.0),
        "bank states must reach exact zero after 10 s of silence"
    );
    assert!(
        frontend.density_scan.iter().all(|&v| v == 0.0),
        "density_scan must reach exact zero after 10 s of silence"
    );

    // Check pre-flush per-sample states and squared intermediates across the production
    // decay tail (48 kHz, beta = 0.25) so in-block subnormals cannot hide behind hop-end flush.
    let mut scalar_probe =
        AuditoryFrontEnd::selected(geometry.space.clone(), params.fs, hop, geometry.window).bank;
    let complex_burst: Vec<Complex32> = burst.iter().map(|&x| Complex32::new(x, 0.0)).collect();
    let complex_silence = vec![Complex32::default(); hop];
    scalar_probe.input.clear();
    scalar_probe.input.extend_from_slice(&complex_burst);
    scalar_probe.read_scalar();
    let mut prev_z = scalar_probe.previous.clone();
    let mut isolated_quad_subnormals = 0usize;
    for frame in 0..400 {
        scalar_probe.input.clear();
        scalar_probe.input.extend_from_slice(&complex_silence);
        let mut sample_in_hop = 0usize;
        scalar_probe.read_scalar_observing(|stage3| {
            for (c, &z) in stage3.iter().enumerate() {
                assert!(
                    !z.re.is_subnormal() && !z.im.is_subnormal(),
                    "pre-flush stage3 subnormal at frame {frame} ch {c}"
                );
                assert!(
                    !z.norm_sqr().is_subnormal(),
                    "pre-flush norm_sqr subnormal at frame {frame} ch {c}"
                );
                let p = prev_z[c];
                isolated_quad_subnormals += usize::from((z.re * z.re).is_subnormal())
                    + usize::from((z.im * z.im).is_subnormal())
                    + usize::from((z.re * p.re).is_subnormal())
                    + usize::from((z.im * p.im).is_subnormal())
                    + usize::from((z.re * (-p.im)).is_subnormal())
                    + usize::from((z.im * p.re).is_subnormal());
                prev_z[c] = z;
            }
            sample_in_hop += 1;
            if sample_in_hop.is_multiple_of(BANK_FLUSH_BLOCK) || sample_in_hop == hop {
                for z in &mut prev_z {
                    if !(z.re.abs() >= BANK_STATE_FLUSH || z.im.abs() >= BANK_STATE_FLUSH) {
                        *z = Complex32::default();
                    }
                }
            }
        });
        prev_z.copy_from_slice(&scalar_probe.previous);
    }
    // Isolated phase-crossing component products near zero are permitted, but sustained
    // quadratic subnormal exposure must not occur (< 100 across ~35M sample-channels).
    assert!(
        isolated_quad_subnormals < 100,
        "sustained pre-flush quadratic subnormals: {isolated_quad_subnormals}"
    );

    // Verify SIMD lanes stay bit-identical to scalar on EVERY transition hop (not only
    // after full decay), for both 512-sample and non-64-multiple (70-sample) hops, with a
    // non-16-multiple channel count.
    let space = Log2Space::new(55., 8000., 96);
    assert_ne!(
        Bank::new(&space, 48_000., bank_step(0.25), 0.25)
            .centers
            .len()
            % 16,
        0
    );
    let bits = |bank: &Bank| -> Vec<u32> {
        bank.state
            .iter()
            .flatten()
            .chain(&bank.previous)
            .chain(&bank.correlation)
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .chain(bank.energy.iter().map(|e| e.to_bits()))
            .collect()
    };
    for test_hop in [hop, 70] {
        let initial =
            AuditoryFrontEnd::selected(space.clone(), 48_000., test_hop, geometry.window).bank;
        let hop_burst: Vec<Complex32> = (0..test_hop)
            .map(|i| Complex32::new(burst[i % burst.len()], 0.0))
            .collect();
        let hop_silence = vec![Complex32::default(); test_hop];
        let mut scalar = initial.clone();
        let mut per_hop_expected = Vec::with_capacity(40);
        for frame in 0..40 {
            let input = if frame == 0 { &hop_burst } else { &hop_silence };
            scalar.input.clear();
            scalar.input.extend_from_slice(input);
            scalar.read_scalar();
            per_hop_expected.push(bits(&scalar));
        }
        crate::core::for_each_simd_level!(|name, simd| {
            let mut bank = initial.clone();
            for (frame, expected) in per_hop_expected.iter().enumerate() {
                let input = if frame == 0 { &hop_burst } else { &hop_silence };
                bank.input.clear();
                bank.input.extend_from_slice(input);
                simd.vectorize(|| bank.read_lanes(simd));
                assert_eq!(
                    bits(&bank),
                    *expected,
                    "flush transition mismatch on {name} hop={test_hop} frame={frame}"
                );
            }
        });
    }
}
