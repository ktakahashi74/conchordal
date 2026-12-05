//! core/log2space.rs — Log2 frequency space (octave-based).
//!
//! Provides uniform log2(Hz) mapping used by the auditory front end and kernel convolution.
//! Example: 27.5 Hz → log2(27.5)=4.78, 55 Hz→5.78 (1 octave up).

/// Uniform log2(Hz) frequency space.
#[derive(Clone, Debug)]
pub struct Log2Space {
    pub fmin: f32,
    pub fmax: f32,
    pub bins_per_oct: u32,
    pub centers_hz: Vec<f32>,
    pub centers_log2: Vec<f32>,
    pub step_log2: f32,
}

/// Shared production grid for runtime analysis and body fallbacks.
pub(crate) fn production_space(sample_rate: u32) -> Result<Log2Space, String> {
    let fmin = 55.0 * 2.0_f32.powf(-140.0 / 96.0);
    for k in (689..=751).rev() {
        // Round the shared bank/grid boundary only once, after the f64 expression.
        let fmax = 8000.0_f64.max(55.0 * 2.0_f64.powf((f64::from(k) + 0.5) / 96.0)) as f32;
        let space = Log2Space::new(fmin, fmax, 96);
        match crate::core::auditory_frontend::validate_sample_rate(&space, sample_rate) {
            Ok(()) => return Ok(space),
            Err(error) if k == 689 => return Err(error),
            Err(_) => {}
        }
    }
    unreachable!("production range has a nonempty k interval")
}

/// Continuous autonomous Voice pitch limits, independent of the auditory lattice.
pub(crate) fn voice_pitch_range_hz() -> (f32, f32) {
    (55.0 * 2.0_f32.powf(-7.0 / 8.0), 8000.0)
}

impl Log2Space {
    pub(crate) fn voice_pitch_bounds(&self) -> (f32, f32) {
        let (lo, hi) = voice_pitch_range_hz();
        let bounds = (lo.max(self.fmin), hi.min(self.fmax));
        if bounds.0 <= bounds.1 {
            bounds
        } else {
            // Nonproduction placeholder spaces retain their existing fallback range.
            (self.fmin, self.fmax)
        }
    }

    pub(crate) fn voice_pitch_bounds_log2(&self) -> (f32, f32) {
        let (lo, hi) = self.voice_pitch_bounds();
        (lo.log2(), hi.log2())
    }

    /// Create a log2-space grid between fmin..fmax (inclusive).
    pub fn new(fmin: f32, fmax: f32, bins_per_oct: u32) -> Self {
        assert!(
            fmin.is_finite() && fmax.is_finite() && fmin > 0.0 && fmax > fmin,
            "Log2Space bounds must be finite and ordered"
        );
        assert!(bins_per_oct > 0);

        let lo = fmin.log2();
        let hi = fmax.log2();
        let step_log2 = 1.0 / bins_per_oct as f32;
        let n_bins = ((hi - lo) / step_log2).floor() as usize + 1;

        let centers_log2: Vec<f32> = (0..n_bins).map(|i| lo + i as f32 * step_log2).collect();
        let centers_hz: Vec<f32> = centers_log2.iter().map(|&x| 2f32.powf(x)).collect();

        Self {
            fmin,
            fmax,
            bins_per_oct,
            centers_hz,
            centers_log2,
            step_log2,
        }
    }

    /// Number of bins.
    #[inline]
    pub fn n_bins(&self) -> usize {
        self.centers_hz.len()
    }

    /// F2 boundary check. Hard `assert` in every profile: the comparison is O(1)
    /// and a misaligned scan is a programming error, not a runtime condition.
    #[inline]
    pub fn assert_scan_len<T>(&self, scan: &[T]) {
        assert_eq!(scan.len(), self.n_bins(), "scan length mismatch");
    }

    #[inline]
    pub fn assert_scan_len_named<T>(&self, scan: &[T], name: &str) {
        assert_eq!(scan.len(), self.n_bins(), "scan length mismatch: {name}");
    }

    /// Return Δlog2 per bin (1/bins_per_oct).
    #[inline]
    pub fn step(&self) -> f32 {
        self.step_log2
    }

    /// Find nearest bin index for given frequency.
    /// Returns `None` if `hz` is outside `[fmin, fmax]`.
    pub fn index_of_freq(&self, hz: f32) -> Option<usize> {
        if !hz.is_finite() || hz < self.fmin || hz > self.fmax {
            return None;
        }
        Some(self.nearest_index(hz))
    }

    /// Find nearest bin index, clamping to space boundaries for out-of-range
    /// frequencies.
    ///
    /// Returns `0` as a sentinel for empty spaces.
    pub fn nearest_index(&self, hz: f32) -> usize {
        let n = self.centers_hz.len();
        if n == 0 {
            return 0;
        }
        if hz.is_nan() || hz <= 0.0 {
            return 0;
        }
        if hz <= self.fmin {
            return 0;
        }
        if hz >= self.fmax {
            return n - 1;
        }
        let l = hz.log2();
        let idx = ((l - self.centers_log2[0]) / self.step_log2).round() as i64;
        idx.clamp(0, (n - 1) as i64) as usize
    }

    /// Map Hz to a continuous bin position (0..n_bins-1).
    fn bin_pos_of_freq(&self, hz: f32) -> Option<f32> {
        if !hz.is_finite() || hz < self.fmin || hz > self.fmax {
            return None;
        }
        let l = hz.log2();
        let pos = (l - self.centers_log2[0]) / self.step_log2;
        if pos.is_finite() { Some(pos) } else { None }
    }

    /// Find nearest bin index for a log2(Hz) coordinate.
    pub fn index_of_log2(&self, log2_hz: f32) -> Option<usize> {
        if !log2_hz.is_finite() {
            return None;
        }
        let hz = 2f32.powf(log2_hz);
        self.index_of_freq(hz)
    }

    /// Return an inclusive bin range for a possibly out-of-bounds frequency range.
    ///
    /// The requested range is clamped to this space. Returns `None` only for an
    /// empty space or non-finite input.
    pub fn bin_range_of_freqs(&self, min_hz: f32, max_hz: f32) -> Option<(usize, usize)> {
        if self.n_bins() == 0 || !min_hz.is_finite() || !max_hz.is_finite() {
            return None;
        }
        let lo = min_hz.min(max_hz).max(self.fmin).min(self.fmax);
        let hi = min_hz.max(max_hz).max(self.fmin).min(self.fmax);
        let idx_lo = self.nearest_index(lo);
        let idx_hi = self.nearest_index(hi);
        if idx_lo <= idx_hi {
            Some((idx_lo, idx_hi))
        } else {
            Some((idx_hi, idx_lo))
        }
    }

    pub fn freq_of_index(&self, i: usize) -> f32 {
        self.centers_hz[i]
    }
}

/// Linear interpolation on a scan using a continuous bin position.
///
/// This keeps the legacy edge behavior used by `Landscape` sampling:
/// `pos` values outside [0, n-1] are saturated by index clamping.
#[inline]
pub(crate) fn sample_scan_linear_at_pos(scan: &[f32], pos: f32) -> f32 {
    if scan.is_empty() || !pos.is_finite() {
        return 0.0;
    }
    let pos = pos.clamp(0.0, scan.len().saturating_sub(1) as f32);
    let idx_base = pos.floor();
    let idx = idx_base as usize;
    let frac = pos - idx_base;
    let idx0 = idx.min(scan.len().saturating_sub(1));
    let idx1 = (idx0 + 1).min(scan.len().saturating_sub(1));
    let v0 = scan.get(idx0).copied().unwrap_or(0.0);
    let v1 = scan.get(idx1).copied().unwrap_or(v0);
    v0 + (v1 - v0) * frac
}

/// Sample a Log2Space-aligned scan by linear interpolation in log2-frequency.
///
/// Outside the space, invalid frequency or non-finite data yields zero.
/// A misaligned `scan` is a caller bug and panics instead.
pub fn sample_scan_linear_log2(space: &Log2Space, scan: &[f32], freq_hz: f32) -> f32 {
    space.assert_scan_len_named(scan, "sample_scan_linear_log2");
    let Some(pos) = space.bin_pos_of_freq(freq_hz) else {
        return 0.0;
    };
    crate::core::float::finite_or(sample_scan_linear_at_pos(scan, pos), 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log2space_basic() {
        let s = Log2Space::new(27.5, 880.0, 12);
        assert!(s.n_bins() > 0);
        assert!(s.centers_hz[0] >= 27.5);
        assert!(s.centers_hz.last().unwrap() <= &880.1);
        let idx = s.index_of_freq(55.0).unwrap();
        let ratio = s.centers_hz[idx] / s.centers_hz[0];
        // One octave ≈ factor 2
        assert!(ratio > 1.9 && ratio < 2.1);
    }

    #[test]
    fn test_log2space_geometric_spacing() {
        let s = Log2Space::new(55.0, 3520.0, 24);
        let ratios: Vec<f32> = s.centers_hz.windows(2).map(|w| w[1] / w[0]).collect();
        let target = ratios[0];
        assert!(ratios.iter().all(|&r| (r / target - 1.0).abs() < 1e-6));
        assert!(s.centers_hz.windows(2).all(|w| w[1] > w[0]));
        assert!(s.centers_hz[0] >= s.fmin);
        assert!(s.centers_hz.last().unwrap() <= &s.fmax);
    }

    #[test]
    fn sample_scan_linear_log2_out_of_range_and_invalid_returns_zero() {
        let space = Log2Space::new(100.0, 6400.0, 24);
        let scan = vec![0.5f32; space.n_bins()];
        assert_eq!(sample_scan_linear_log2(&space, &scan, 80.0), 0.0);
        assert_eq!(sample_scan_linear_log2(&space, &scan, 9000.0), 0.0);
        assert_eq!(sample_scan_linear_log2(&space, &scan, f32::NAN), 0.0);
        assert_eq!(sample_scan_linear_log2(&space, &scan, f32::INFINITY), 0.0);
    }

    #[test]
    fn sample_scan_linear_log2_interpolates_between_neighbor_bins() {
        let space = Log2Space::new(100.0, 6400.0, 24);
        let n = space.n_bins();
        let i = n / 3;
        let mut scan = vec![0.0f32; n];
        scan[i] = 0.0;
        scan[i + 1] = 1.0;

        // Midpoint in log-frequency between neighboring centers.
        let f_mid = (space.centers_hz[i] * space.centers_hz[i + 1]).sqrt();
        let got = sample_scan_linear_log2(&space, &scan, f_mid);
        assert!((got - 0.5).abs() < 5e-5, "got={got}");
    }

    #[test]
    fn sample_scan_linear_at_pos_saturates_outside_scan() {
        let scan = [0.25f32, 0.5, 0.75];

        assert_eq!(sample_scan_linear_at_pos(&scan, -0.5), 0.25);
        assert_eq!(sample_scan_linear_at_pos(&scan, 8.0), 0.75);
        assert_eq!(sample_scan_linear_at_pos(&scan, f32::NAN), 0.0);
    }

    #[test]
    fn index_of_freq_handles_fmax_and_non_finite_values() {
        let space = Log2Space::new(100.0, 1234.0, 24);
        let last = space.n_bins() - 1;

        assert_eq!(space.index_of_freq(space.fmax), Some(last));
        assert_eq!(space.index_of_freq(f32::NAN), None);
        assert_eq!(space.index_of_freq(f32::INFINITY), None);
        assert_eq!(space.index_of_log2(f32::NAN), None);
    }

    #[test]
    fn bin_range_of_freqs_clamps_to_space_bounds() {
        let space = Log2Space::new(100.0, 1234.0, 24);
        let last = space.n_bins() - 1;

        assert_eq!(space.bin_range_of_freqs(20.0, 20_000.0), Some((0, last)));
        assert_eq!(space.bin_range_of_freqs(20_000.0, 20.0), Some((0, last)));
        assert_eq!(space.bin_range_of_freqs(f32::NAN, 200.0), None);
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: sample_scan_linear_log2")]
    fn sample_scan_linear_log2_panics_on_len_mismatch() {
        let space = Log2Space::new(100.0, 6400.0, 24);
        let scan = vec![0.5f32; space.n_bins() - 1];
        let _ = sample_scan_linear_log2(&space, &scan, 200.0);
    }

    #[test]
    #[should_panic(expected = "scan length mismatch: probe")]
    fn assert_scan_len_named_reports_the_scan_name() {
        let space = Log2Space::new(100.0, 6400.0, 24);
        space.assert_scan_len_named(&[0.0f32; 2], "probe");
    }

    #[test]
    fn nearest_index_clamps_out_of_range_and_special_values() {
        let space = Log2Space::new(100.0, 6400.0, 24);
        let last = space.n_bins() - 1;

        assert_eq!(space.nearest_index(10.0), 0);
        assert_eq!(space.nearest_index(10_000.0), last);
        assert_eq!(space.nearest_index(f32::NAN), 0);
        assert_eq!(space.nearest_index(f32::NEG_INFINITY), 0);
        assert_eq!(space.nearest_index(f32::INFINITY), last);
    }
    #[test]
    fn hr2_sample_rate_selects_maximal_safe_production_grid() {
        for (sample_rate, k, bins) in [
            (48000, 751, 892),
            (44100, 751, 892),
            (32000, 751, 892),
            (24000, 740, 881),
            (22050, 729, 870),
            (16351, 689, 830),
        ] {
            let space = production_space(sample_rate).unwrap();
            let expected = 8000.0_f64.max(55.0 * 2.0_f64.powf((f64::from(k) + 0.5) / 96.0)) as f32;
            assert_eq!(space.fmax, expected, "{sample_rate} Hz must select k={k}");
            assert_eq!(space.n_bins(), bins);
            super::super::auditory_frontend::validate_sample_rate(&space, sample_rate).unwrap();
            assert_eq!(space.voice_pitch_bounds(), voice_pitch_range_hz());
            if k < 751 {
                let next = Log2Space::new(
                    space.fmin,
                    8000.0_f64.max(55.0 * 2.0_f64.powf((f64::from(k) + 1.5) / 96.0)) as f32,
                    96,
                );
                assert!(
                    super::super::auditory_frontend::validate_sample_rate(&next, sample_rate)
                        .is_err()
                );
            }
            println!(
                "HR2_RATE fs={sample_rate} k={k} fmax={} bins={}",
                space.fmax,
                space.n_bins()
            );
        }
        assert!(production_space(16350).unwrap_err().contains("Nyquist"));
        let mut config = crate::config::AppConfig::default();
        config.audio.sample_rate = 16350;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("Nyquist")
        );
        config.audio.sample_rate = 16351;
        config.validate().unwrap();
    }
}
