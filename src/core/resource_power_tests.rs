//! `linear_power_scan`: physical mean-square power per Log2Space bin from the bank.
use super::AuditoryFrontEnd;
use crate::core::landscape::LandscapeParams;
use crate::core::stream::analysis::AnalysisGeometry;

fn production() -> (AuditoryFrontEnd, AnalysisGeometry, LandscapeParams) {
    let (geometry, params) = crate::runtime::body_metabolism_test_core();
    let front = AuditoryFrontEnd::selected(
        geometry.space.clone(),
        params.fs,
        geometry.hop,
        geometry.window,
    );
    (front, geometry, params)
}

fn settling_hops(geometry: &AnalysisGeometry) -> usize {
    geometry.window.div_ceil(geometry.hop) + 8
}

fn sine(hz: f32, amplitude: f32, fs: f32) -> impl Fn(usize) -> f32 {
    move |n| amplitude * (std::f32::consts::TAU * hz * n as f32 / fs).sin()
}

/// Feed `pcm(sample)` through a fresh front end; return the settled power scan.
fn settled_power(pcm: impl Fn(usize) -> f32) -> Vec<f32> {
    let (mut front, geometry, params) = production();
    let mut audio = vec![0.0; geometry.hop];
    for hop in 0..settling_hops(&geometry) {
        for (i, x) in audio.iter_mut().enumerate() {
            *x = pcm(hop * geometry.hop + i);
        }
        front.process(&audio, &params);
    }
    let mut power = vec![0.0; geometry.space.n_bins()];
    front.linear_power_scan(&mut power);
    power
}

fn total(power: &[f32]) -> f64 {
    power.iter().map(|&p| f64::from(p)).sum()
}

// Flora's resource scale is defined on this unit: amplitude 0.03 has mean square 0.00045.
// Coverage division makes a sine exact up to boxcar ripple and f32 rounding (measured
// <= 3e-4 over the support).
#[test]
fn sine_power_sums_to_its_mean_square_across_the_support() {
    let (_, geometry, params) = production();
    for hz in [
        30.0, 55.0, 110.0, 220.0, 440.0, 1000.0, 3000.0, 8000.0, 12000.0,
    ] {
        let power = settled_power(sine(hz, 0.03, params.fs));
        let ratio = total(&power) / 0.00045;
        assert!((ratio - 1.0).abs() <= 1e-3, "{hz} Hz: ratio {ratio}");
        // The power sits at the tone, not spread over the channels that hear it.
        let peak = geometry.space.nearest_index(hz);
        let near: f64 = power[peak.saturating_sub(1)..=(peak + 1).min(power.len() - 1)]
            .iter()
            .map(|&p| f64::from(p))
            .sum();
        assert!(near / total(&power) > 0.99, "{hz} Hz: {near}");
    }
}

// Broadband power inside the bank's support agrees with Parseval on the same samples. The
// edge fade at the support boundaries loses about 1%; 2% bounds it.
#[test]
fn broadband_noise_time_average_matches_fft_band_power() {
    let (mut front, geometry, params) = production();
    let hops = 400;
    let noise: Vec<f32> = crate::core::utils::white_noise(geometry.hop * hops, 11)
        .into_iter()
        .map(|x| 0.1 * x)
        .collect();
    let start = settling_hops(&geometry);
    let mut power = vec![0.0; geometry.space.n_bins()];
    let mut mean = 0.0;
    for (h, hop) in noise.chunks(geometry.hop).enumerate() {
        front.process(hop, &params);
        if h >= start {
            front.linear_power_scan(&mut power);
            mean += total(&power);
        }
    }
    mean /= (hops - start) as f64;
    let segment = &noise[start * geometry.hop..];
    let n = segment.len();
    let mut fft: Vec<_> = segment
        .iter()
        .map(|&x| rustfft::num_complex::Complex64::new(f64::from(x), 0.0))
        .collect();
    rustfft::FftPlanner::<f64>::new()
        .plan_fft_forward(n)
        .process(&mut fft);
    let df = f64::from(params.fs) / n as f64;
    let support = f64::from(geometry.space.fmin)..=f64::from(geometry.space.fmax);
    let band: f64 = (1..n / 2)
        .filter(|&k| support.contains(&(k as f64 * df)))
        .map(|k| 2.0 * fft[k].norm_sqr() / (n * n) as f64)
        .sum();
    let ratio = mean / band;
    assert!((ratio - 1.0).abs() <= 0.02, "ratio {ratio}");
}

#[test]
fn silence_publishes_zero_power() {
    let power = settled_power(|_| 0.0);
    assert!(power.iter().all(|&p| p == 0.0));
}

#[test]
#[should_panic(expected = "linear_power_scan")]
fn power_scan_length_is_checked() {
    let (front, _, _) = production();
    front.linear_power_scan(&mut [0.0; 3]);
}

#[test]
fn power_observer_continues_the_bank_and_waits_a_window_after_reset() {
    let (mut front, geometry, params) = production();
    assert!(front.ready(), "a new front end starts from silent history");
    let tone = sine(440.0, 0.03, params.fs);
    let hop_of = |h: usize| -> Vec<f32> {
        (0..geometry.hop)
            .map(|i| tone(h * geometry.hop + i))
            .collect()
    };
    for h in 0..12 {
        front.process(&hop_of(h), &params);
    }
    let mut observer = front.power_observer();
    let mut expected = vec![0.0; geometry.space.n_bins()];
    for h in 12..16 {
        let audio = hop_of(h);
        front.process(&audio, &params);
        front.linear_power_scan(&mut expected);
        observer.process(&audio);
        assert_eq!(
            observer
                .power()
                .unwrap()
                .iter()
                .map(|p| p.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
        );
    }
    front.reset();
    observer.reset();
    let warmup = geometry.window.div_ceil(geometry.hop);
    for h in 1..=warmup {
        let audio = hop_of(16 + h);
        front.process(&audio, &params);
        observer.process(&audio);
        let ready = h * geometry.hop >= geometry.window;
        assert_eq!(front.ready(), ready);
        assert_eq!(observer.power().is_some(), ready);
    }
}

#[cfg(feature = "profile-alloc")]
#[test]
fn power_projection_allocates_nothing() {
    let (mut front, geometry, params) = production();
    let tone = sine(440.0, 0.03, params.fs);
    let audio: Vec<f32> = (0..geometry.hop).map(&tone).collect();
    let mut observer = front.power_observer();
    let mut power = vec![0.0; geometry.space.n_bins()];
    for _ in 0..4 {
        front.process(&audio, &params);
        observer.process(&audio);
    }
    crate::runtime_profile::begin_allocations();
    for _ in 0..16 {
        front.process(&audio, &params);
        front.linear_power_scan(&mut power);
        observer.process(&audio);
    }
    let counts = crate::runtime_profile::finish_allocations().unwrap();
    assert_eq!((counts.count, counts.bytes), (0, 0));
    assert!(observer.power().is_some_and(|p| p.iter().any(|&x| x > 0.0)));
}
